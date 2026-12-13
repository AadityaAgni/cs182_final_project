"""Figures comparing the methods: one run per (method, depth), the given seed of a wandb group (no LR sweeps).

For every finished run in the group with that seed, the per-epoch metrics come from wandb and the Jacobian
spectra + gradient norms from the 182-checkpoints Modal volume (<run id>/jacobians/step_XXXXXX.npz, every 50
steps). Both are cached in visualization/data/<run id>/, so only the first call downloads.

    uv run python visualization/visualize.py                          # group "final", seed 0 -> visualization/figures/final_s0/
    uv run python visualization/visualize.py --group final --seed 1

Notes on what is plotted:
  * the Jacobian is measured with autograd, so for backward mode it is the *modified* backward map (the polar
    factor Q of D W), not the forward Jacobian D W; for forward / forward_rescaled it is the true Jacobian of the
    orthogonalized-weight network (forward_rescaled's rescale acts on gradient vectors, a no-op on the probes)
  * the residual MLP records pre-activations, so its "layer" Jacobians and gradient norms are w.r.t. a^(l)
  * runs from the old motivation/ scripts (config "mode", or "residuals" without "method") are read as well
"""
import argparse
import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parent
PROJECT = "aniketht-university-of-california-berkeley/182_final_project"
VOLUME = "182-checkpoints"
STEPS_PER_EPOCH = 391  # ceil(50000 / 128)
ZERO_TOL = 1e-5  # σ < ZERO_TOL·σ_max counts as zero (dead ReLU directions; float noise in the SVD of Q)

METHODS = ["baseline", "forward", "forward_rescaled", "backward", "residual", "alpha_analytical",
           "alpha_analytical_weak", "alpha_learned", "alpha_learned_sigmoid"]
LABEL = {"baseline": "baseline", "forward": "forward mode", "forward_rescaled": "forward mode, rescaled",
         "backward": "backward mode", "residual": "residual", "alpha_analytical": "alpha (α = c/L)",
         "alpha_analytical_weak": "alpha (α = c)", "alpha_learned": "alpha, learned α",
         "alpha_learned_sigmoid": "alpha, learned sigmoid α"}
COLOR = {"baseline": "#2a78d6", "forward": "#eb6834", "forward_rescaled": "#1baf7a", "backward": "#eda100",
         "residual": "#e87ba4", "alpha_analytical": "#008300", "alpha_analytical_weak": "#008300",
         "alpha_learned": "#6250d6", "alpha_learned_sigmoid": "#e34948"}
LS = {"baseline": "-", "forward": "--", "forward_rescaled": ":", "backward": "-", "residual": "-",
      "alpha_analytical": "-", "alpha_analytical_weak": "--", "alpha_learned": "-", "alpha_learned_sigmoid": "-"}
STYLE = {"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.labelsize": 10,
         "axes.spines.top": False, "axes.spines.right": False}
K_FMT = FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0")


# ----------------------------------------------------------------------------- data

def method_of(config: dict) -> str:
    if "method" in config:
        return config["method"]
    if "mode" in config:  # old motivation/main.py
        return {"none": "baseline"}.get(config["mode"], config["mode"])
    return "residual"  # old motivation/residual_main.py


def find_runs(group: str, seed: int) -> dict:
    """(method, depth) -> wandb run: the latest finished run in `group` with this seed."""
    import wandb

    runs = {}
    for r in sorted(wandb.Api(timeout=60).runs(PROJECT, filters={"group": group}), key=lambda r: r.created_at):
        if r.state == "finished" and r.config.get("seed", 0) == seed:
            runs[method_of(r.config), r.config["num_layers"]] = r
    return runs


def download(run, cache: Path) -> Path:
    """Cache one run's config, per-epoch metrics and Jacobian files in cache/<run id>/."""
    import modal

    d = cache / run.id
    if (d / "done").exists():
        return d
    (d / "jacobians").mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(dict(run.config, name=run.name, run_id=run.id), indent=2))
    keys = ["epoch", "train/loss", "train/acc", "test/loss", "test/acc"]
    rows = [{k.replace("/", "_"): row.get(k) for k in keys} for row in run.scan_history(keys=keys)]
    rows = [r for r in rows if r["epoch"] is not None]
    if not rows:  # wandb can take a few minutes to make a just-finished run's history available
        print(f"skipping {run.name}: no per-epoch metrics in wandb yet, try again later")
        return None
    (d / "metrics.json").write_text(json.dumps(rows, indent=1))
    vol = modal.Volume.from_name(VOLUME)
    files = [e.path for e in vol.listdir(f"{run.id}/jacobians")]

    def get(path):
        with open(d / "jacobians" / Path(path).name, "wb") as f:
            vol.read_file_into_fileobj(path, f)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(get, files))
    (d / "done").touch()
    print(f"downloaded {run.name} ({len(files)} Jacobian files)")
    return d


def load_run(d: Path) -> dict:
    config = json.loads((d / "config.json").read_text())
    files = sorted((d / "jacobians").glob("step_*.npz"), key=lambda f: int(f.stem[5:]))
    steps = np.array([int(f.stem[5:]) for f in files])
    if method_of(config) == "residual" and "method" not in config:
        steps = steps - steps // (STEPS_PER_EPOCH + 1)  # old residual_main.py named files by wandb step (+1/epoch)
    L = config["num_layers"]
    S, G = [], []
    for f in files:
        with np.load(f) as z:
            S.append([z[f"layer_{i}_to_{i + 1}"] for i in range(L - 1)])
            G.append([float(z[f"grad_norms_{i}_{i + 1}"]) for i in range(L)])
    S = np.array(S, np.float64)  # [T, L-1, width]
    S = np.where(S >= ZERO_TOL * S.max(-1, keepdims=True), S, 0.0)
    return dict(steps=steps, S=S, G=np.array(G), lr=config["lr"],
                epochs=json.loads((d / "metrics.json").read_text()))


# ----------------------------------------------------------------------------- spectrum statistics

def nz_min(S):  # [..., n] -> smallest nonzero σ
    m = np.where(S > 0, S, np.inf).min(-1)
    return np.where(np.isinf(m), np.nan, m)


def cond(S):
    return S.max(-1) / nz_min(S)


def entropy(S):
    with np.errstate(invalid="ignore", divide="ignore"):
        p = S / S.sum(-1, keepdims=True)  # all-zero spectrum (dead layer) -> NaN
        return -np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0).sum(-1)


def nz_var(S):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanvar(np.where(S > 0, S, np.nan), axis=-1)


def rolling(x, w):
    if w <= 1 or len(x) < w:
        return x
    out = np.full(len(x), np.nan)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out[w // 2: w // 2 + len(x) - w + 1] = (c[w:] - c[:-w]) / w
    return out


def geo_mean(v, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.exp(np.nanmean(np.log(np.where(v > 0, v, np.nan)), axis))


# ----------------------------------------------------------------------------- figure helpers

def layer_axis(ax, n, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    if n <= 8:
        (ax.set_yticks if axis == "y" else ax.set_xticks)(range(n))
    else:
        a.set_major_locator(MaxNLocator(nbins=8, integer=True))


def method_grid(methods, depths, **kw):
    """One row per method, one column per depth."""
    fig, axes = plt.subplots(len(methods), len(depths), figsize=(3.0 * len(depths), 2.9 * len(methods)),
                             layout="constrained", squeeze=False, **kw)
    for i, m in enumerate(methods):
        axes[i][0].annotate(LABEL[m], (-0.42, 0.5), xycoords="axes fraction", rotation=90, va="center",
                            ha="center", fontsize=12, fontweight="bold", color=COLOR[m])
    for j, L in enumerate(depths):
        axes[0][j].set_title(f"{L} layers")
    return fig, axes


def no_run(ax):
    ax.axis("off")
    ax.text(0.5, 0.5, "no run", ha="center", va="center", transform=ax.transAxes, color="#898781")


def legend_right(ax, axes=None):
    """Legend to the right of `ax`, with every label used anywhere in `axes` (default: just ax)."""
    handles = {}
    for a in np.ravel(axes) if axes is not None else [ax]:
        for h, label in zip(*a.get_legend_handles_labels()):
            handles.setdefault(label, h)
    ax.legend(handles.values(), handles.keys(), frameon=False, fontsize=8, loc="center left",
              bbox_to_anchor=(1.0, 0.5))


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


# ----------------------------------------------------------------------------- figures

def fig_heatmap(runs, methods, depths, out, name, stat, label, title, log=False, cmap="magma",
                ylabel="layer  (i → i+1)"):
    """[layer x step] heatmap of a per-layer statistic for every run, one color scale across all runs."""
    data = {k: stat(r).T for k, r in runs.items()}
    vals = np.concatenate([d.ravel() for d in data.values()])
    vals = vals[np.isfinite(vals)]
    norm = LogNorm(vals[vals > 0].min(), vals.max()) if log else plt.Normalize(vals.min(), vals.max())
    fig, axes = method_grid(methods, depths)
    for i, m in enumerate(methods):
        for j, L in enumerate(depths):
            ax = axes[i][j]
            if (m, L) not in runs:
                no_run(ax)
                continue
            steps, d = runs[m, L]["steps"], data[m, L]
            im = ax.imshow(d, aspect="auto", origin="lower", cmap=cmap, norm=norm, interpolation="nearest",
                           extent=[steps[0], steps[-1], -0.5, d.shape[0] - 0.5])
            layer_axis(ax, d.shape[0])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.xaxis.set_major_formatter(K_FMT)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == len(methods) - 1:
                ax.set_xlabel("train step")
            if j == 0:
                ax.set_ylabel(ylabel)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01, aspect=40)
    cb.set_label(label)
    cb.outline.set_visible(False)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    save(fig, out, name)


def fig_minmax_depth(runs, methods, depths, out, name, which, title):
    """Largest and smallest-nonzero σ vs layer: mean ± std over training ("avg"), or at one saved step."""
    fig, axes = method_grid(methods, depths, sharey=True)
    for i, m in enumerate(methods):
        for j, L in enumerate(depths):
            ax = axes[i][j]
            if (m, L) not in runs:
                no_run(ax)
                continue
            S = runs[m, L]["S"]
            x = np.arange(S.shape[1])
            for vals, c, lab in ((S.max(-1), "#e34948", "largest"), (nz_min(S), "#2a78d6", "smallest nonzero")):
                if which == "avg":
                    mu, sd = np.nanmean(vals, 0), np.nanstd(vals, 0)
                    ax.errorbar(x, mu, yerr=np.vstack([np.minimum(sd, mu * (1 - 1e-3)), sd]), marker="o", ms=2.5,
                                lw=1.3, capsize=1.5, elinewidth=0.8, color=c, label=lab)
                else:
                    ax.plot(x, vals[which], marker="o", ms=2.5, lw=1.3, color=c, label=lab)
            layer_axis(ax, len(x), "x")
            ax.set_xlim(-0.5, len(x) - 0.5)
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.3)
            if i == len(methods) - 1:
                ax.set_xlabel("layer  (i → i+1)")
    axes[0][0].set_ylabel("singular value")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    save(fig, out, name)


def fig_spread(runs, methods, depths, out):
    """Variance of the nonzero spectrum vs layer, mean ± std over training."""
    fig, axes = method_grid(methods, depths, sharey="row")
    for i, m in enumerate(methods):
        for j, L in enumerate(depths):
            ax = axes[i][j]
            if (m, L) not in runs:
                no_run(ax)
                continue
            v = nz_var(runs[m, L]["S"])
            ax.errorbar(np.arange(v.shape[1]), np.nanmean(v, 0), yerr=np.nanstd(v, 0), marker="o", ms=2.5, lw=1.3,
                        capsize=1.5, elinewidth=0.8, color="#1baf7a")
            layer_axis(ax, v.shape[1], "x")
            ax.set_xlim(-0.5, v.shape[1] - 0.5)
            ax.grid(axis="y", alpha=0.3)
            if i == len(methods) - 1:
                ax.set_xlabel("layer  (i → i+1)")
        axes[i][0].set_ylabel("var of nonzero σ")
    fig.suptitle("Spread of the singular value spectrum vs layer depth (time-averaged; y-scale per row)",
                 fontsize=13, fontweight="bold")
    save(fig, out, "spectral_spread")


def fig_early_layer_norm(runs, methods, depths, out, layers=(1, 2), window=5):
    """Spectral norm of layer k's Jacobian over training, one curve per depth; one row per method."""
    cols = {L: mpl.colormaps["viridis"](i / max(1, len(depths) - 1) * 0.9) for i, L in enumerate(depths)}
    fig, axes = plt.subplots(len(methods), len(layers), figsize=(6.0 * len(layers), 3.0 * len(methods)),
                             layout="constrained", squeeze=False, sharex=True)
    for i, m in enumerate(methods):
        for j, k in enumerate(layers):
            ax = axes[i][j]
            for L in depths:
                r = runs.get((m, L))
                if r is None or r["S"].shape[1] < k:
                    continue
                s = r["S"][:, k - 1].max(-1)
                ax.plot(r["steps"], s, lw=0.5, alpha=0.25, color=cols[L])
                ax.plot(r["steps"], rolling(s, window), lw=2, color=cols[L], label=f"{L} layers")
            ax.xaxis.set_major_formatter(K_FMT)
            ax.grid(alpha=0.3)
            ax.set_title(f"{LABEL[m]} — layer {k}  ({k - 1} → {k})", color=COLOR[m])
            if i == len(methods) - 1:
                ax.set_xlabel("train step")
            if j == 0:
                ax.set_ylabel("largest singular value")
        legend_right(axes[i][-1])
    fig.suptitle(f"Spectral norm of early-layer Jacobians over training (bold: {window}-save rolling mean)",
                 fontsize=13, fontweight="bold")
    save(fig, out, "early_layer_spectral_norm")


def fig_depth_profiles(runs, methods, depths, out):
    """Per depth: σ_max, smallest-nonzero σ and gradient norm vs layer (geometric mean over training)."""
    rows = [("σ_max", lambda r: r["S"].max(-1)), ("smallest nonzero σ", lambda r: nz_min(r["S"])),
            ("‖∂loss/∂h^(l)‖ (batch)", lambda r: r["G"])]
    fig, axes = plt.subplots(len(rows), len(depths), figsize=(3.0 * len(depths), 2.9 * len(rows)),
                             layout="constrained", squeeze=False, sharey="row")
    for i, (lab, f) in enumerate(rows):
        for j, L in enumerate(depths):
            ax = axes[i][j]
            for m in methods:
                if (m, L) in runs:
                    g = geo_mean(f(runs[m, L]))
                    ax.plot(np.arange(len(g)), g, marker="o", ms=2.5, lw=1.5, color=COLOR[m], ls=LS[m], zorder=3 if LS[m] != "-" else 2, label=LABEL[m])
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.3)
            layer_axis(ax, L, "x")
            if i == 0:
                ax.set_title(f"{L} layers")
            if i == len(rows) - 1:
                ax.set_xlabel("layer")
        axes[i][0].set_ylabel(lab)
    legend_right(axes[0][-1], axes)
    fig.suptitle("Jacobian spectrum and gradient through depth (geometric mean over training; exact zeros skipped)",
                 fontsize=13, fontweight="bold")
    save(fig, out, "compare_depth_profiles")


def fig_grad_ratio_time(runs, methods, depths, out):
    """Gradient at the first hidden layer relative to the last, over training."""
    fig, axes = plt.subplots(1, len(depths), figsize=(3.0 * len(depths), 3.2), layout="constrained", sharey=True,
                             squeeze=False)
    for ax, L in zip(axes[0], depths):
        for m in methods:
            if (m, L) in runs:
                r = runs[m, L]
                ax.plot(r["steps"] / STEPS_PER_EPOCH, r["G"][:, 0] / r["G"][:, -1], lw=1.5, color=COLOR[m],
                        ls=LS[m], zorder=3 if LS[m] != "-" else 2, label=LABEL[m])
        ax.set_yscale("log")
        ax.axhline(1, color="#52514e", lw=0.8, ls="--")
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"{L} layers")
        ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("‖∂L/∂h⁽⁰⁾‖ / ‖∂L/∂h⁽ᴸ⁻¹⁾‖")
    legend_right(axes[0][-1], axes)
    fig.suptitle("Gradient reaching the first hidden layer, relative to the last (1 = no vanishing)",
                 fontsize=13, fontweight="bold")
    save(fig, out, "compare_grad_ratio_time")


def fig_spectra(runs, methods, depths, out):
    """Pooled histogram of log10 σ (nonzero) over all layer pairs, first vs last saved step."""
    fig, axes = plt.subplots(1, len(depths), figsize=(3.0 * len(depths), 3.2), layout="constrained", sharey=True,
                             squeeze=False)
    bins = np.linspace(-0.8, 0.6, 141)
    for ax, L in zip(axes[0], depths):
        for m in methods:
            if (m, L) not in runs:
                continue
            S = runs[m, L]["S"]
            for t, ls in ((0, ":"), (-1, "-")):
                s = S[t][S[t] > 0]
                ax.hist(np.log10(s), bins, histtype="step", density=True, color=COLOR[m], ls=ls, lw=1.3,
                        label=f"{LABEL[m]} ({'start' if t == 0 else 'end'})")
        ax.axvline(0, color="#52514e", lw=0.8, ls="--")
        ax.set_xlim(-0.8, 0.6)
        ax.set_title(f"{L} layers")
        ax.set_xlabel("log10 σ (nonzero)")
    axes[0][0].set_ylabel("density")
    legend_right(axes[0][-1], axes)
    fig.suptitle("Pooled singular value distribution (dotted: step 0, solid: end of training)",
                 fontsize=13, fontweight="bold")
    save(fig, out, "compare_spectra")


def fig_final_accuracy(runs, methods, depths, out):
    """Final test accuracy vs depth, labelled with each run's learning rate."""
    fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
    for m in methods:
        pts = [(L, runs[m, L]) for L in depths if (m, L) in runs]
        if not pts:
            continue
        ys = [r["epochs"][-1]["test_acc"] for _, r in pts]
        ax.plot([L for L, _ in pts], ys, marker="o", lw=2, color=COLOR[m], ls=LS[m], zorder=3 if LS[m] != "-" else 2, label=LABEL[m])
        for (L, r), y in zip(pts, ys):
            ax.annotate(f"{r['lr']:g}", (L, y), textcoords="offset points", xytext=(5, -3), fontsize=7,
                        color="#52514e")
    ax.set_xscale("log", base=2)
    ax.set_xticks(depths, [str(L) for L in depths])
    n_epochs = max(r["epochs"][-1]["epoch"] for r in runs.values())
    ax.set(xlabel="layers", ylabel=f"CIFAR-10 test accuracy ({n_epochs} epochs)",
           title="Final test accuracy vs depth (labels: learning rate)")
    ax.grid(alpha=0.3)
    legend_right(ax)
    save(fig, out, "compare_test_acc")


def fig_epoch_curves(runs, methods, depths, out, key, ylabel, name):
    """A per-epoch metric, one panel per depth, methods overlaid."""
    fig, axes = plt.subplots(1, len(depths), figsize=(3.6 * len(depths), 3.4), layout="constrained", sharey=True,
                             squeeze=False)
    for ax, L in zip(axes[0], depths):
        for m in methods:
            if (m, L) in runs:
                eps = runs[m, L]["epochs"]
                ax.plot([e["epoch"] for e in eps], [e[key] for e in eps], marker="o", ms=3, color=COLOR[m],
                        ls=LS[m], zorder=3 if LS[m] != "-" else 2, label=LABEL[m])
        ax.set_title(f"{L} layers")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(ylabel)
    legend_right(axes[0][-1], axes)
    save(fig, out, name)


def fig_grad_norm_vs_layer(runs, methods, depths, out, epochs=(0, 1, 5, 10, 20)):
    """Batch gradient norm vs layer at the start of training and after the listed epochs."""
    fig, axes = plt.subplots(len(depths), len(epochs), figsize=(3.6 * len(epochs), 2.8 * len(depths)),
                             sharey="row", squeeze=False, layout="constrained")
    for i, L in enumerate(depths):
        for j, e in enumerate(epochs):
            ax = axes[i][j]
            for m in methods:
                if (m, L) in runs:
                    r = runs[m, L]
                    t = int(np.abs(r["steps"] - e * STEPS_PER_EPOCH).argmin())  # nearest saved step
                    ax.plot(range(L), r["G"][t], marker="o", ms=3, color=COLOR[m], ls=LS[m], zorder=3 if LS[m] != "-" else 2, label=LABEL[m])
            ax.set_yscale("log")
            layer_axis(ax, L, "x")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(f"epoch {e}")
            if i == len(depths) - 1:
                ax.set_xlabel("layer")
            if j == 0:
                ax.set_ylabel(f"{L} layers\n" + r"$\|\partial \ell / \partial h^{(l)}\|$")
    legend_right(axes[0][-1], axes)
    save(fig, out, "2_grad_norm_vs_layer")


def fig_condition_number(runs, methods, depths, out):
    """Condition number (σ_max / smallest nonzero σ) of each inter-layer Jacobian at the first and last saved step."""
    fig, axes = plt.subplots(len(depths), 2, figsize=(9, 2.8 * len(depths)), sharey="row", squeeze=False,
                             layout="constrained")
    for i, L in enumerate(depths):
        for m in methods:
            if (m, L) in runs:
                c = cond(runs[m, L]["S"])
                for j, t in enumerate((0, -1)):
                    axes[i][j].plot(range(1, L), c[t], marker="o", ms=3, color=COLOR[m], ls=LS[m], zorder=3 if LS[m] != "-" else 2, label=LABEL[m])
        for j, title in enumerate(["first step", "last step"]):
            ax = axes[i][j]
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(title)
            if i == len(depths) - 1:
                ax.set_xlabel(r"layer $l$ (Jacobian $\partial h^{(l)} / \partial h^{(l-1)}$)")
            if j == 0:
                ax.set_ylabel(f"{L} layers\ncondition number")
    legend_right(axes[0][-1], axes)
    save(fig, out, "3_condition_number_vs_layer")


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", default="final")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, help="default: visualization/figures/<group>_s<seed>/")
    a = p.parse_args()
    a.out = a.out or ROOT / "figures" / f"{a.group}_s{a.seed}"
    a.out.mkdir(parents=True, exist_ok=True)

    found = find_runs(a.group, a.seed)
    print(f"group {a.group!r}, seed {a.seed}: {len(found)} runs")
    dirs = {k: download(r, a.data) for k, r in sorted(found.items())}
    runs = {k: load_run(d) for k, d in dirs.items() if d is not None}
    methods = [m for m in METHODS if any(k[0] == m for k in runs)]
    depths = sorted({L for _, L in runs})
    for m in methods:
        print(f"  {m:17s}", ", ".join(f"L{L} lr {runs[m, L]['lr']:g}" for L in depths if (m, L) in runs))

    with plt.rc_context(STYLE):
        args = (runs, methods, depths, a.out)
        for key, ylabel in [("test_acc", "test accuracy"), ("test_loss", "test loss"),
                            ("train_acc", "train accuracy"), ("train_loss", "train loss")]:
            fig_epoch_curves(*args, key, ylabel, f"1_{key}_vs_epoch")
        fig_grad_norm_vs_layer(*args)
        fig_condition_number(*args)
        fig_final_accuracy(*args)
        fig_heatmap(*args, "heatmap_sigma_max", lambda r: r["S"].max(-1), "largest singular value",
                    "Largest singular value of each inter-layer Jacobian over training")
        fig_heatmap(*args, "heatmap_sigma_min", lambda r: nz_min(r["S"]), "smallest nonzero singular value (log)",
                    "Smallest nonzero singular value of each inter-layer Jacobian over training", log=True)
        fig_heatmap(*args, "heatmap_spectral_entropy", lambda r: entropy(r["S"]), "spectral entropy (nats)",
                    "Spectral entropy of each inter-layer Jacobian over training", cmap="viridis")
        fig_heatmap(*args, "heatmap_grad_norm", lambda r: r["G"], "‖∂loss/∂h^(l)‖ (batch, log)",
                    "Gradient norm at each hidden layer over training", log=True, cmap="viridis",
                    ylabel="hidden layer l")
        fig_minmax_depth(*args, "sigma_minmax_avg", "avg",
                         "Time-averaged largest and smallest nonzero singular value vs layer (± std over steps)")
        fig_minmax_depth(*args, "sigma_minmax_first", 0,
                         "Largest and smallest nonzero singular value vs layer — first train step")
        fig_minmax_depth(*args, "sigma_minmax_last", -1,
                         "Largest and smallest nonzero singular value vs layer — last saved step")
        fig_spread(*args)
        fig_early_layer_norm(*args)
        fig_depth_profiles(*args)
        fig_grad_ratio_time(*args)
        fig_spectra(*args)


if __name__ == "__main__":
    main()
