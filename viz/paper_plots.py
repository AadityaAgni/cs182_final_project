"""Figures for the v1 paper draft: baseline vs forward vs backward vs residual, best LR per method.

Inputs:
  viz/data/<mode>_L<L>/jacobians/step_*.npz        our runs (singular values + grad norms every 50 steps)
  viz/data/best_runs.json, viz/data/sweep_metrics.json
  viz/baseline/residual_jacobians/full/<run>/step_*.npz, viz/baseline/metrics/*.csv   residual runs

    uv run python viz/paper_plots.py      # -> viz/figures/paper/*.png and plots.zip in the repo root
"""
import csv
import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

VIZ = Path(__file__).resolve().parent
DATA, BASE = VIZ / "data", VIZ / "baseline"
OUT = VIZ / "figures" / "paper"
ZIP = VIZ.parent / "plots.zip"

DEPTHS = [2, 4, 8, 32]
METHODS = ["none", "forward", "backward", "residual"]
LABEL = {"none": "baseline", "forward": "forward mode", "backward": "backward mode", "residual": "residual"}
COLOR = {"none": "C7", "forward": "C3", "backward": "C0", "residual": "C2"}
STYLE = {"none": "-", "forward": "--", "backward": "-", "residual": "-"}  # forward dashed: it overlaps backward at cond = 1
RESIDUAL_RUN = {4: "jw6z3gxg", 8: "8neg3djb", 16: "k8dlxt9l", 32: "1e4sc6i0", 64: "9vedlfjz"}
RESIDUAL_LR = 1e-3
STEPS_PER_EPOCH = 391
ZERO_TOL = 1e-5  # σ < ZERO_TOL·σ_max counts as zero (dead ReLU directions)

BEST = json.load(open(DATA / "best_runs.json"))
SWEEP = json.load(open(DATA / "sweep_metrics.json"))["metrics"]


def has(method, L):
    return method != "residual" or L in RESIDUAL_RUN


def jac_dir(method, L):
    if method == "residual":
        return BASE / "residual_jacobians" / "full" / RESIDUAL_RUN[L]
    return DATA / BEST[method][str(L)]["dir"] / "jacobians"


def load_spectra(method, L):
    """steps [T], singular values [T, L-1, 512] (only steps that are multiples of 50, shared by all runs)."""
    files = sorted(f for f in jac_dir(method, L).glob("step_*.npz") if int(f.stem[5:]) % 50 == 0)
    steps = np.array([int(f.stem[5:]) for f in files])
    S = np.stack([[np.load(f)[f"layer_{i}_to_{i + 1}"] for i in range(L - 1)] for f in files])
    return steps, S


def cond(S):
    smax = S.max(-1)
    S = np.where(S > ZERO_TOL * smax[..., None], S, np.inf)
    return smax / S.min(-1)


def entropy(S):
    p = S / S.sum(-1, keepdims=True)
    return -(p * np.log(np.where(p > 0, p, 1))).sum(-1)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def epoch_metrics(method, L):
    """Per-epoch dicts with train_loss, train_acc, test_acc at the method's best LR."""
    if method != "residual":
        return SWEEP[method][str(L)][f"{BEST[method][str(L)]['lr']:g}"]
    test = read_csv(BASE / "metrics" / f"L{L}_test_accuracy.csv")
    train = read_csv(BASE / "metrics" / f"L{L}_training_accuracy.csv")
    loss = read_csv(BASE / "metrics" / f"L{L}_training_loss_step.csv")
    per_epoch = {}
    for r in loss:
        per_epoch.setdefault(int(r["wandb_step"]) // STEPS_PER_EPOCH, []).append(float(r["train/loss_step"]))
    return [dict(epoch=int(te["epoch"]), test_acc=float(te["test/acc"]), train_acc=float(tr["train/acc"]),
                 train_loss=float(np.mean(per_epoch[int(te["epoch"]) - 1]))) for te, tr in zip(test, train)]


def grad_norms_at_epochs(method, L, epochs):
    """Activation-gradient norm per layer [len(epochs), L] at the start of each listed epoch."""
    if method == "residual":
        rows = {int(r["epoch"]): r for r in read_csv(BASE / "metrics" / f"L{L}_activation_gradient_norms.csv")}
        return np.array([[float(rows[min(e + 1, 10)][f"grad_norm/h{l}"]) for l in range(L)] for e in epochs])
    out = []
    for e in epochs:
        step = int(round(min(e, 9) * STEPS_PER_EPOCH / 50)) * 50
        d = np.load(jac_dir(method, L) / f"step_{step:06d}.npz")
        out.append([float(d[f"grad_norms_{l}_{l + 1}"]) for l in range(L)])
    return np.array(out)


def legend_below(fig, axes):
    handles, labels = {}, {}
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), frameon=False)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


def plot_epoch_curves(key, ylabel, name):
    fig, axes = plt.subplots(1, len(DEPTHS), figsize=(4 * len(DEPTHS), 3.4), sharey=True)
    for ax, L in zip(axes, DEPTHS):
        for m in METHODS:
            if has(m, L):
                eps = epoch_metrics(m, L)
                ax.plot([e["epoch"] for e in eps], [e[key] for e in eps], marker="o", ms=3,
                        color=COLOR[m], ls=STYLE[m], label=LABEL[m])
        ax.set_title(f"{L} layers")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(ylabel)
    legend_below(fig, axes)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, name)


def plot_grad_norms():
    epochs = [0, 1, 5, 10]
    fig, axes = plt.subplots(len(DEPTHS), len(epochs), figsize=(3.6 * len(epochs), 2.8 * len(DEPTHS)),
                             sharey="row")
    for i, L in enumerate(DEPTHS):
        g = {m: grad_norms_at_epochs(m, L, epochs) for m in METHODS if has(m, L)}
        for j, e in enumerate(epochs):
            ax = axes[i][j]
            for m, G in g.items():
                ax.plot(range(L), G[j], marker="o", ms=3, color=COLOR[m], ls=STYLE[m], label=LABEL[m])
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if L <= 8:
                ax.set_xticks(range(L))
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(f"epoch {e}")
            if i == len(DEPTHS) - 1:
                ax.set_xlabel("layer")
            if j == 0:
                ax.set_ylabel(f"{L} layers\n" + r"$\|\partial \ell / \partial h^{(l)}\|$")
    legend_below(fig, axes)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "2_grad_norm_vs_layer")


def plot_condition_number():
    fig, axes = plt.subplots(len(DEPTHS), 2, figsize=(9, 2.8 * len(DEPTHS)), sharey="row")
    for i, L in enumerate(DEPTHS):
        for m in METHODS:
            if not has(m, L):
                continue
            steps, S = load_spectra(m, L)
            c = cond(S)
            for j in range(2):
                axes[i][j].plot(range(1, L), c[0 if j == 0 else -1], marker="o", ms=3, color=COLOR[m],
                                ls=STYLE[m], label=LABEL[m], zorder=3 if m == "forward" else 2)
        for j, title in enumerate(["first step", "last step"]):
            ax = axes[i][j]
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if L <= 8:
                ax.set_xticks(range(1, L))
                ax.set_xlim(0.5, L - 0.5)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(title)
            if i == len(DEPTHS) - 1:
                ax.set_xlabel(r"layer $l$ (Jacobian $\partial h^{(l)} / \partial h^{(l-1)}$)")
            if j == 0:
                ax.set_ylabel(f"{L} layers\ncondition number")
    legend_below(fig, axes)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "3_condition_number_vs_layer")


def plot_spectral_entropy():
    H = {(m, L): (lambda s: (s[0], entropy(s[1])))(load_spectra(m, L)) for m in METHODS for L in DEPTHS
         if has(m, L)}
    vmin = min(h.min() for _, h in H.values())
    vmax = max(h.max() for _, h in H.values())
    fig, axes = plt.subplots(len(METHODS), len(DEPTHS), figsize=(3.6 * len(DEPTHS), 2.6 * len(METHODS)))
    for i, m in enumerate(METHODS):
        for j, L in enumerate(DEPTHS):
            ax = axes[i][j]
            if (m, L) not in H:
                ax.axis("off")
                ax.text(0.5, 0.5, "no run", ha="center", va="center", transform=ax.transAxes)
                continue
            steps, h = H[(m, L)]
            im = ax.imshow(h.T, aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax,
                           extent=(steps[0], steps[-1], 0.5, L - 0.5), interpolation="nearest")
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            if i == 0:
                ax.set_title(f"{L} layers")
            if i == len(METHODS) - 1:
                ax.set_xlabel("train step")
            if j == min(k for k, d in enumerate(DEPTHS) if has(m, d)):
                ax.set_ylabel(f"{LABEL[m]}\nlayer")
    fig.tight_layout(rect=(0, 0, 0.92, 1))
    cax = fig.add_axes((0.93, 0.15, 0.015, 0.7))
    fig.colorbar(im, cax=cax, label="spectral entropy")
    save(fig, "4_spectral_entropy_heatmaps")


def plot_lr_sweep():
    rows = [("train_acc", "train accuracy"), ("test_acc", "test accuracy"), ("train_loss", "train loss")]
    fig, axes = plt.subplots(len(rows), len(DEPTHS), figsize=(3.6 * len(DEPTHS), 2.8 * len(rows)), sharey="row")
    for j, L in enumerate(DEPTHS):
        for m in METHODS:
            if not has(m, L):
                continue
            if m == "residual":
                pts = [(RESIDUAL_LR, epoch_metrics(m, L)[-1])]
            else:
                cells = SWEEP[m][str(L)]
                pts = sorted((float(lr), eps[-1]) for lr, eps in cells.items()
                             if len(eps) == 10 and np.isfinite(eps[-1]["train_loss"]) and eps[-1]["test_acc"] > 0.1001)
            for i, (key, _) in enumerate(rows):
                axes[i][j].plot([lr for lr, _ in pts], [e[key] for _, e in pts], marker="o", ms=4,
                                color=COLOR[m], ls=STYLE[m], label=LABEL[m])
        for i, (_, ylab) in enumerate(rows):
            ax = axes[i][j]
            ax.set_xscale("log")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(f"{L} layers")
            if i == len(rows) - 1:
                ax.set_xlabel("learning rate")
            if j == 0:
                ax.set_ylabel(ylab)
    legend_below(fig, axes)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "5_lr_sweep")


if __name__ == "__main__":
    plot_epoch_curves("test_acc", "test accuracy", "1_test_acc_vs_epoch")
    plot_epoch_curves("train_loss", "train loss", "1b_train_loss_vs_epoch")
    plot_grad_norms()
    plot_condition_number()
    plot_spectral_entropy()
    plot_lr_sweep()
    with zipfile.ZipFile(ZIP, "w") as z:
        for f in sorted(OUT.glob("*.png")):
            z.write(f, f"plots/{f.name}")
    print("wrote", ZIP)
