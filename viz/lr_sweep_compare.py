"""L=32 LR sweep: plain baseline vs backward-mode Jacobian orthogonalization.

Per-epoch metrics are in viz/data/lr_sweep_L32.json (setup described in its "setup" field):
SGD, batch 128, 10 epochs, width 512, kaiming init, one run per (mode, lr).

    uv run python viz/lr_sweep_compare.py      # -> viz/figures/lr_sweep_L32.png + table on stdout
"""
import json, math, os
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "viz", "figures", "lr_sweep_L32.png")
DATA = os.path.join(ROOT, "viz", "data", "lr_sweep_L32.json")
COLORS = {"plain": "#2a78d6", "backward": "#eb6834"}  # categorical slots 1, 2
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load():
    d = json.load(open(DATA))
    return {mode: {float(lr): eps for lr, eps in r.items()} for mode, r in d["runs"].items()}


def table(runs):
    lrs = sorted(set(runs["plain"]) | set(runs["backward"]))
    hdr = f"{'lr':>7s} | {'train loss':^17s} | {'train acc':^15s} | {'test acc (final)':^15s} | {'test acc (best)':^15s}"
    print(hdr); print(f"{'':>7s} | {'plain':>8s} {'bw':>8s} | {'plain':>7s} {'bw':>7s} | {'plain':>7s} {'bw':>7s} | {'plain':>7s} {'bw':>7s}")
    print("-" * len(hdr))
    for lr in lrs:
        p, b = runs["plain"].get(lr), runs["backward"].get(lr)
        f = lambda r, k: r[-1][k] if r else float("nan")
        best = lambda r: max(e["test_acc"] for e in r) if r else float("nan")
        print(f"{lr:7g} | {f(p,'train_loss'):8.3f} {f(b,'train_loss'):8.3f} | {f(p,'train_acc'):7.3f} {f(b,'train_acc'):7.3f} "
              f"| {f(p,'test_acc'):7.3f} {f(b,'test_acc'):7.3f} | {best(p):7.3f} {best(b):7.3f}")


def style(ax, title, ylabel, xlabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9); ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5)


def plot(runs):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), facecolor="#fcfcfb")
    for ax in axs.flat: ax.set_facecolor("#fcfcfb")
    best_lr = {m: max(runs[m], key=lambda lr: runs[m][lr][-1]["test_acc"]) for m in runs}
    for col, key, ylab in [(0, "test_acc", "final test accuracy"), (1, "train_loss", "final train loss")]:
        ax = axs[0, col]
        for mode, c in COLORS.items():
            lrs = sorted(runs[mode]); ys = [runs[mode][lr][-1][key] for lr in lrs]
            ok = [(lr, y) for lr, y in zip(lrs, ys) if math.isfinite(y) and not (key == "test_acc" and y <= 0.1001)]
            ax.plot([x for x, _ in ok], [y for _, y in ok], "-o", color=c, lw=2, ms=7, mec="#fcfcfb", mew=2, label=mode)
            for lr, y in zip(lrs, ys):
                if (lr, y) not in ok:  # diverged
                    ax.plot(lr, ok[-1][1] if key == "train_loss" else 0.1, "x", color=c, ms=9, mew=2)
                    ax.annotate("diverged", (lr, 0.1 if key == "test_acc" else ok[-1][1]), textcoords="offset points",
                                xytext=(-8, 8), ha="right", fontsize=8, color=INK2)
            b = best_lr[mode]
            ax.annotate(f"{runs[mode][b][-1][key]:.3f}", (b, runs[mode][b][-1][key]), textcoords="offset points",
                        xytext=(0, 9 if (key == "test_acc" or mode == "plain") else -15), ha="center", fontsize=8.5, color=INK)
        ax.set_xscale("log")
        style(ax, f"{'Test accuracy' if col == 0 else 'Train loss'} after 10 epochs vs learning rate", ylab, "learning rate (SGD)")
    for col, key, ylab in [(0, "test_acc", "test accuracy"), (1, "train_loss", "train loss")]:
        ax = axs[1, col]
        for mode, c in COLORS.items():
            r = runs[mode][best_lr[mode]]
            ax.plot([e["epoch"] for e in r], [e[key] for e in r], "-o", color=c, lw=2, ms=6, mec="#fcfcfb", mew=1.5,
                    label=f"{mode} (lr={best_lr[mode]:g})")
            ax.annotate(f"{mode}, lr={best_lr[mode]:g}", (r[-1]["epoch"], r[-1][key]), textcoords="offset points",
                        xytext=(-4, 8 if mode == "plain" or key == "train_loss" else -16), ha="right", fontsize=8.5, color=INK)
        style(ax, f"{'Test accuracy' if col == 0 else 'Train loss'} per epoch, each at its best lr", ylab, "epoch")
    axs[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("32-layer MLP on CIFAR-10: plain vs backward Jacobian orthogonalization (1 seed per point)",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor=fig.get_facecolor())
    print("saved", OUT)


if __name__ == "__main__":
    runs = load()
    table(runs)
    plot(runs)
