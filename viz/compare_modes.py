"""Baseline vs forward vs backward orthogonalization: the jacobian_stuff.ipynb plots, one row per mode.

Each <ckpt_dir>/<run_id>/jacobians/step_XXXXXX.npz (written by motivation/monitor.py) holds
    layer_i_to_{i+1}   512 singular values of d h^(i+1) / d h^(i) for the first example of the batch
    grad_norms_{i}_{i+1}  ‖∂loss/∂h^(i)‖ over the whole batch (the gradient actually used in training)
NOTE: the Jacobian is measured with autograd, so for mode=backward it is the *modified* backward map, not
the forward Jacobian D W: the polar factor Q in both backward variants (the rescale is per gradient vector;
on the basis vectors autograd probes with it is a no-op, since Q's active rows already have unit norm).
For forward it is the true Jacobian of the orthogonalized-weight network.

    uv run python viz/compare_modes.py                       # figures -> viz/figures/
    uv run python viz/compare_modes.py --ckpt-dir checkpoints_v2 --out viz/figures
"""
import argparse
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator

# W&B run ids of the 10-epoch CIFAR-10 sweeps (jacobian_every=50).
#   forward      W -> √2·polar(W)  (ReLU gain, as in Kaiming init)
#   backward     Newton–Schulz polar Q of J = D W, then grad rescaled to ‖grad_out‖ per sample
#   *_old        first versions: forward without √2, backward without the rescale. Both lose ~√2 per layer
#                because ReLU zeroes ~half the directions.
RUNS = {
    "none": {2: "9mcwigco", 4: "gsmdj039", 8: "dundqgev", 16: "luekpzsr", 32: "1fkxj3t7", 64: "sryfz7ey"},
    "forward": {2: "2ce4wttb", 4: "j0irdcad", 8: "dnzkk27o", 16: "ivjen8xg", 32: "z3ib4h91", 64: "bltns9oj"},
    "backward": {2: "7hb66wor", 4: "r6uaxzho", 8: "4hokneni", 16: "g3vv7gae", 32: "vmbaos6g", 64: "jt41yfmo"},
    "forward_old": {2: "qfmqisag", 4: "cyvkxqjc", 8: "26egp46d", 16: "2f779mf1", 32: "b1tx2n11", 64: "poja8yz4"},
    "backward_old": {2: "p0kvv2s8", 4: "qyyt5a2l", 8: "zmgd7nzr", 16: "sqwv4eld", 32: "d893d0vj", 64: "ccz3bgk8"},
}
TEST_ACC = {
    "none": {2: .3835, 4: .3989, 8: .4159, 16: .3953, 32: .3774, 64: .3774},
    "forward": {2: .3887, 4: .4048, 8: .4459, 16: .4421, 32: .4348, 64: .4051},
    "backward": {2: .3753, 4: .3770, 8: .3595, 16: .3593, 32: .3008, 64: .2484},
    "forward_old": {2: .3711, 4: .3529, 8: .2897, 16: .2173, 32: .1068, 64: .1000},
    "backward_old": {2: .3742, 4: .3731, 8: .3496, 16: .2873, 32: .2048, 64: .1579},
}
GRID_MODES = ["none", "forward", "backward"]  # one row each in the notebook-style grids
MODE_LABEL = {"none": "baseline", "forward": "forward orth. (√2)", "backward": "backward orth. (NS + rescale)",
              "forward_old": "forward orth., old (no √2)", "backward_old": "backward orth., old (no rescale)"}
MODE_COLOR = {"none": "#52514e", "forward": "#d6402a", "backward": "#2a78d6",
              "forward_old": "#eea395", "backward_old": "#95bdeb"}
MODE_LS = {"none": "-", "forward": "--", "backward": "-", "forward_old": ":", "backward_old": ":"}
ZERO_TOL = 1e-5  # σ < ZERO_TOL·σ_max counts as zero (dead ReLU directions; float noise in SVD of Q)
STEPS_PER_EPOCH = 391

STEP_RE = re.compile(r"step_(\d+)\.npz$")
STYLE = {
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
}
K_FMT = FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0")


def load_run(run_dir: Path) -> dict:
    files = sorted((run_dir / "jacobians").glob("step_*.npz"), key=lambda f: int(STEP_RE.search(f.name).group(1)))
    steps, sv, gn = [], {}, {}
    for f in files:
        steps.append(int(STEP_RE.search(f.name).group(1)))
        with np.load(f) as z:
            for k in z.files:
                if k.startswith("layer_"):
                    sv.setdefault(int(k.split("_")[1]), []).append(z[k])
                elif k.startswith("grad_norms_"):
                    gn.setdefault(int(k.split("_")[2]), []).append(float(z[k]))
    S = np.stack([np.stack(sv[i]) for i in sorted(sv)], 1).astype(np.float64)  # [T, L-1, 512]
    S = np.where(S >= ZERO_TOL * S.max(-1, keepdims=True), S, 0.0)
    G = np.array([gn[i] for i in sorted(gn)]).T if gn else None  # [T, L]
    return {"steps": np.array(steps), "S": S, "G": G}


def nz_min(S):  # [..., 512] -> smallest nonzero
    m = np.where(S > 0, S, np.inf).min(-1)
    return np.where(np.isinf(m), np.nan, m)


def entropy(S):
    with np.errstate(invalid="ignore"):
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


def layer_axis(ax, n, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    if n <= 16:
        (ax.set_yticks if axis == "y" else ax.set_xticks)(range(n))
    else:
        a.set_major_locator(MaxNLocator(nbins=8, integer=True))


def grid(modes, depths, **kw):
    fig, axes = plt.subplots(len(modes), len(depths), figsize=(3.0 * len(depths), 2.9 * len(modes)),
                             layout="constrained", squeeze=False, **kw)
    for i, m in enumerate(modes):
        axes[i][0].annotate(MODE_LABEL[m], (-0.42, 0.5), xycoords="axes fraction", rotation=90, va="center",
                            ha="center", fontsize=12, fontweight="bold", color=MODE_COLOR[m])
    for j, L in enumerate(depths):
        axes[0][j].set_title(f"{L} layers")
    return fig, axes


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


# ----------------------------------------------------------------------------- figures (notebook cells)

def fig_heatmap(data, modes, depths, out, name, label, title, log=False, cmap="magma", ylabel="layer  (i → i+1)"):
    """Cells 5/6/14: [layer x step] heatmap per run, shared color scale across all modes and depths."""
    vals = np.concatenate([d[1].ravel() for d in data.values()])
    vals = vals[np.isfinite(vals)]
    norm = LogNorm(vals[vals > 0].min(), vals.max()) if log else plt.Normalize(vals.min(), vals.max())
    fig, axes = grid(modes, depths)
    for i, m in enumerate(modes):
        for j, L in enumerate(depths):
            ax = axes[i][j]
            steps, d = data[m, L]
            n = d.shape[0]
            im = ax.imshow(d, aspect="auto", origin="lower", cmap=cmap, norm=norm, interpolation="nearest",
                           extent=[steps[0], steps[-1], -0.5, n - 0.5])
            layer_axis(ax, n)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.xaxis.set_major_formatter(K_FMT)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == len(modes) - 1:
                ax.set_xlabel("train step")
            if j == 0:
                ax.set_ylabel(ylabel)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01, aspect=40)
    cb.set_label(label)
    cb.outline.set_visible(False)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    save(fig, out, name)


def fig_minmax_depth(runs, modes, depths, out, name, which, title):
    """Cells 7/9/10: largest and smallest-nonzero σ vs layer (time mean ± std, or one step)."""
    fig, axes = grid(modes, depths, sharey=True)
    for i, m in enumerate(modes):
        for j, L in enumerate(depths):
            ax, S = axes[i][j], runs[m, L]["S"]
            n = S.shape[1]
            x = np.arange(n)
            for vals, c, lab in ((S.max(-1), "C3", "largest"), (nz_min(S), "C0", "smallest nonzero")):
                if which == "avg":
                    mu, sd = np.nanmean(vals, 0), np.nanstd(vals, 0)
                    ax.errorbar(x, mu, yerr=np.vstack([np.minimum(sd, mu * (1 - 1e-3)), sd]), marker="o", ms=2.5,
                                lw=1.3, capsize=1.5, elinewidth=0.8, color=c, label=lab)
                else:
                    ax.plot(x, vals[which], marker="o", ms=2.5, lw=1.3, color=c, label=lab)
            layer_axis(ax, n, "x")
            ax.set_xlim(-0.5, n - 0.5)
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.3)
            if i == len(modes) - 1:
                ax.set_xlabel("layer  (i → i+1)")
    axes[0][0].set_ylabel("singular value")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    save(fig, out, name)


def fig_spread(runs, modes, depths, out):
    """Cell 12: variance of the nonzero spectrum vs layer, mean ± std over train steps."""
    fig, axes = grid(modes, depths, sharey="row")
    for i, m in enumerate(modes):
        for j, L in enumerate(depths):
            ax, v = axes[i][j], nz_var(runs[m, L]["S"])
            n = v.shape[1]
            ax.errorbar(np.arange(n), np.nanmean(v, 0), yerr=np.nanstd(v, 0), marker="o", ms=2.5, lw=1.3,
                        capsize=1.5, elinewidth=0.8, color="C2")
            layer_axis(ax, n, "x")
            ax.set_xlim(-0.5, n - 0.5)
            ax.grid(axis="y", alpha=0.3)
            if i == len(modes) - 1:
                ax.set_xlabel("layer  (i → i+1)")
        axes[i][0].set_ylabel("var of nonzero σ")
    fig.suptitle("Spread of the singular value spectrum vs layer depth (time-averaged; y-scale per row)",
                 fontsize=13, fontweight="bold")
    save(fig, out, "spectral_spread")


def fig_early_layer_norm(runs, modes, depths, out, layers=(1, 2), window=5):
    """Cell 15: spectral norm of layer k's Jacobian over training, one curve per depth; one row per mode."""
    cols = {L: mpl.colormaps["viridis"](i / max(1, len(depths) - 1) * 0.9) for i, L in enumerate(depths)}
    fig, axes = plt.subplots(len(modes), len(layers), figsize=(6.0 * len(layers), 3.0 * len(modes)),
                             layout="constrained", squeeze=False, sharex=True)
    for i, m in enumerate(modes):
        for j, k in enumerate(layers):
            ax = axes[i][j]
            for L in depths:
                r = runs[m, L]
                if r["S"].shape[1] < k:
                    continue
                s = r["S"][:, k - 1].max(-1)
                ax.plot(r["steps"], s, lw=0.5, alpha=0.25, color=cols[L])
                ax.plot(r["steps"], rolling(s, window), lw=2, color=cols[L], label=f"{L} layers")
            ax.xaxis.set_major_formatter(K_FMT)
            ax.grid(alpha=0.3)
            ax.set_title(f"{MODE_LABEL[m]} — layer {k}  ({k - 1} → {k})", color=MODE_COLOR[m])
            if i == len(modes) - 1:
                ax.set_xlabel("train step")
            if j == 0:
                ax.set_ylabel("largest singular value")
        axes[i][-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(f"Spectral norm of early-layer Jacobians over training (bold: {window}-save rolling mean)",
                 fontsize=13, fontweight="bold")
    save(fig, out, "early_layer_spectral_norm")


# ----------------------------------------------------------------------------- figures (head-to-head)

def fig_overlay_depth(runs, modes, depths, out):
    """Per depth: time-averaged σ_max, smallest-nonzero σ and gradient norm vs layer, modes overlaid."""
    rows = [("σ_max", lambda r: r["S"].max(-1)), ("smallest nonzero σ", lambda r: nz_min(r["S"])),
            ("‖∂loss/∂h^(l)‖ (batch)", lambda r: r["G"])]
    fig, axes = plt.subplots(len(rows), len(depths), figsize=(3.0 * len(depths), 2.9 * len(rows)),
                             layout="constrained", squeeze=False, sharey="row")
    for i, (lab, f) in enumerate(rows):
        for j, L in enumerate(depths):
            ax = axes[i][j]
            for m in modes:
                v = f(runs[m, L])
                if v is None:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    g = np.exp(np.nanmean(np.log(np.where(v > 0, v, np.nan)), 0))  # geo. mean over steps, zeros skipped
                ax.plot(np.arange(len(g)), g, marker="o", ms=2.5, lw=1.5, color=MODE_COLOR[m], label=MODE_LABEL[m],
                        ls=MODE_LS[m], zorder=3 if m == "forward" else 2)
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.3)
            layer_axis(ax, len(g), "x")
            if i == 0:
                ax.set_title(f"{L} layers")
            if i == len(rows) - 1:
                ax.set_xlabel("layer")
        axes[i][0].set_ylabel(lab)
    axes[0][-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Baseline vs forward vs backward: Jacobian spectrum and gradient through depth "
                 "(geometric mean over training; exact zeros skipped)", fontsize=13, fontweight="bold")
    save(fig, out, "compare_depth_profiles")


def fig_grad_time(runs, modes, depths, out):
    """Gradient at the first hidden layer relative to the last, over training."""
    fig, axes = plt.subplots(1, len(depths), figsize=(3.0 * len(depths), 3.2), layout="constrained", sharey=True)
    for ax, L in zip(axes, depths):
        for m in modes:
            r = runs[m, L]
            ax.plot(r["steps"] / STEPS_PER_EPOCH, r["G"][:, 0] / r["G"][:, -1], lw=1.5, color=MODE_COLOR[m],
                    label=MODE_LABEL[m], ls=MODE_LS[m])  # exact 0 (dead network) is dropped by the log axis
        ax.set_yscale("log")
        ax.axhline(1, color="#52514e", lw=0.8, ls="--")
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"{L} layers")
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("‖∂L/∂h⁽⁰⁾‖ / ‖∂L/∂h⁽ᴸ⁻¹⁾‖")
    axes[-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Gradient reaching the first hidden layer, relative to the last (1 = no vanishing)",
                 fontsize=13, fontweight="bold")
    save(fig, out, "compare_grad_ratio_time")


def fig_spectra(runs, modes, depths, out):
    """Pooled histogram of log10 σ (nonzero) over all layer pairs, first vs last saved step."""
    fig, axes = plt.subplots(1, len(depths), figsize=(3.0 * len(depths), 3.2), layout="constrained", sharey=True)
    bins = np.linspace(-0.8, 0.6, 141)
    for ax, L in zip(axes, depths):
        for m in modes:
            S = runs[m, L]["S"]
            for t, ls in ((0, ":"), (-1, "-")):
                s = S[t][S[t] > 0]
                ax.hist(np.log10(s), bins, histtype="step", density=True, color=MODE_COLOR[m], ls=ls, lw=1.3,
                        label=f"{MODE_LABEL[m]} ({'start' if t == 0 else 'end'})")
        ax.axvline(0, color="#52514e", lw=0.8, ls="--")
        ax.set_xlim(-0.8, 0.6)
        ax.set_title(f"{L} layers")
        ax.set_xlabel("log10 σ (nonzero)")
    axes[0].set_ylabel("density")
    axes[-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Pooled singular value distribution (dotted: step 0, solid: end of training)",
                 fontsize=13, fontweight="bold")
    save(fig, out, "compare_spectra")


def fig_accuracy(modes, depths, out):
    fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
    for m in modes:
        ax.plot(depths, [TEST_ACC[m][L] for L in depths], marker="o", lw=2, color=MODE_COLOR[m], label=MODE_LABEL[m],
                ls=MODE_LS[m])
    ax.axhline(0.1, color="#52514e", lw=0.8, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xticks(depths, [str(L) for L in depths])
    ax.set(xlabel="layers", ylabel="CIFAR-10 test accuracy (10 epochs)", title="Final test accuracy vs depth")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    save(fig, out, "compare_test_acc")


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-dir", type=Path, default=root.parent / "checkpoints_v2")
    p.add_argument("--out", type=Path, default=root / "figures")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    all_modes, modes, depths = list(RUNS), GRID_MODES, sorted(RUNS["none"])
    runs = {(m, L): load_run(a.ckpt_dir / RUNS[m][L]) for m in all_modes for L in depths}
    for (m, L), r in runs.items():
        assert r["S"].shape[1] == L - 1, (m, L, r["S"].shape)

    with plt.rc_context(STYLE):
        top = {k: (r["steps"], r["S"].max(-1).T) for k, r in runs.items() if k[0] in modes}
        fig_heatmap(top, modes, depths, a.out, "heatmap_sigma_max", "largest singular value",
                    "Largest singular value of each inter-layer Jacobian over training")
        bot = {k: (r["steps"], nz_min(r["S"]).T) for k, r in runs.items() if k[0] in modes}
        fig_heatmap(bot, modes, depths, a.out, "heatmap_sigma_min", "smallest nonzero singular value (log)",
                    "Smallest nonzero singular value of each inter-layer Jacobian over training", log=True)
        ent = {k: (r["steps"], entropy(r["S"]).T) for k, r in runs.items() if k[0] in modes}
        fig_heatmap(ent, modes, depths, a.out, "heatmap_spectral_entropy", "spectral entropy (nats)",
                    "Spectral entropy of each inter-layer Jacobian over training")
        grads = {k: (r["steps"], r["G"].T) for k, r in runs.items() if k[0] in modes}
        fig_heatmap(grads, modes, depths, a.out, "heatmap_grad_norm", "‖∂loss/∂h^(l)‖ (batch, log)",
                    "Gradient norm at each hidden layer over training", log=True, cmap="viridis", ylabel="hidden layer l")
        fig_minmax_depth(runs, modes, depths, a.out, "sigma_minmax_avg", "avg",
                         "Time-averaged largest and smallest nonzero singular value vs layer (± std over steps)")
        fig_minmax_depth(runs, modes, depths, a.out, "sigma_minmax_first", 0,
                         "Largest and smallest nonzero singular value vs layer — first train step")
        fig_minmax_depth(runs, modes, depths, a.out, "sigma_minmax_last", -1,
                         "Largest and smallest nonzero singular value vs layer — last saved step")
        fig_spread(runs, modes, depths, a.out)
        fig_early_layer_norm(runs, modes, depths, a.out)
        fig_overlay_depth(runs, all_modes, depths, a.out)
        fig_grad_time(runs, all_modes, depths, a.out)
        fig_spectra(runs, modes, depths, a.out)
        fig_accuracy(all_modes, depths, a.out)


if __name__ == "__main__":
    main()
