"""LR sweep: plain vs forward vs backward Jacobian orthogonalization, per depth.

Reads per-epoch metrics from viz/data/sweep_metrics.json (setup in its "setup" field) and plots final test
accuracy and final train loss vs learning rate, one column per depth. Diverged runs are marked with x.

    uv run python viz/lr_sweep_compare.py      # -> viz/figures/lr_sweep.png + table on stdout
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "sweep_metrics.json")
OUT = os.path.join(ROOT, "figures", "lr_sweep.png")
MODES = {"none": ("baseline", "#52514e", "-"), "forward": ("forward orth. (√2)", "#d6402a", "--"),
         "backward": ("backward orth. (NS + rescale)", "#2a78d6", "-")}  # same styling as compare_modes.py
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def final(eps, key):
    """Last-epoch value, or None if the run diverged (nan loss / chance accuracy / fewer than 10 epochs)."""
    e = eps[-1]
    if len(eps) < 10 or not math.isfinite(e["train_loss"]) or e["test_acc"] <= 0.1001:
        return None
    return e[key]


def main():
    m = json.load(open(DATA))["metrics"]
    depths = sorted({int(L) for mode in m for L in m[mode]})
    lrs = sorted({float(lr) for mode in m for L in m[mode] for lr in m[mode][L]})

    print(f"{'L':>3s} {'mode':9s} " + " ".join(f"{lr:>7g}" for lr in lrs) + "   best")
    for L in depths:
        for mode in MODES:
            cells = m[mode][str(L)]
            vals = [final(cells[f"{lr:g}"], "test_acc") if f"{lr:g}" in cells else None for lr in lrs]
            best = max((v, lr) for v, lr in zip(vals, lrs) if v is not None)
            print(f"{L:3d} {mode:9s} " + " ".join(f"{v:7.3f}" if v is not None else "    div" for v in vals)
                  + f"   {best[0]:.3f} @ {best[1]:g}")

    fig, axs = plt.subplots(2, len(depths), figsize=(3.4 * len(depths), 6.4), facecolor="#fcfcfb",
                            sharey="row", layout="constrained")
    for j, L in enumerate(depths):
        for i, (key, ylab) in enumerate([("test_acc", "final test accuracy"), ("train_loss", "final train loss")]):
            ax = axs[i][j]
            ax.set_facecolor("#fcfcfb")
            for mode, (label, color, ls) in MODES.items():
                cells = m[mode][str(L)]
                pts = [(lr, final(cells[f"{lr:g}"], key)) for lr in lrs if f"{lr:g}" in cells]
                ok = [(x, y) for x, y in pts if y is not None]
                ax.plot([x for x, _ in ok], [y for _, y in ok], marker="o", ms=5, lw=1.8, ls=ls, color=color,
                        label=label, mec="#fcfcfb", mew=1.2)
                for x, y in pts:
                    if y is None:  # diverged: x at the bottom (acc) / top (loss) of the panel
                        ax.plot(x, 0.0 if key == "test_acc" else 1.0, "x", color=color, ms=8, mew=2,
                                transform=ax.get_xaxis_transform(), clip_on=False)
                if key == "test_acc" and ok:
                    bx, by = max(ok, key=lambda p: p[1])
                    ax.plot(bx, by, marker="o", ms=10, mfc="none", mec=color, mew=1.5)
            ax.set_xscale("log")
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8.5)
            if i == 0:
                ax.set_title(f"{L} layers", color=INK, fontsize=11)
            else:
                ax.set_xlabel("learning rate (SGD)", color=INK2, fontsize=9)
            if j == 0:
                ax.set_ylabel(ylab, color=INK2, fontsize=9)
    axs[0][-1].legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("CIFAR-10 MLP, 10 epochs: learning-rate sweep per depth "
                 "(ring = best lr per mode, x = diverged, 1 seed per point)", x=0.01, ha="left", fontsize=12.5,
                 color=INK)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor=fig.get_facecolor())
    print("saved", OUT)


if __name__ == "__main__":
    main()
