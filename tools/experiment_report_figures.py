"""Figure layouts for the CIFAR-10 report.

The layer panels, shared scales, and colors follow viz/paper_plots.py (1c3ab799).
"""
import io
from collections import defaultdict
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullFormatter
import numpy as np


BASE_LABELS = {"none": "baseline", "forward": "forward mode", "backward": "backward mode",
               "residual": "residual", "forward_rescaled": "forward rescaled",
               "alpha_analytical": "alpha analytical", "alpha_analytical_weak": "alpha analytical weak",
               "alpha_learned": "alpha learned", "alpha_learned_sigmoid": "alpha learned sigmoid"}
COLORS = ("#7f7f7f", "#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b")
MARKERS = ("o", "s", "^", "D", "P", "v")


class Report:
    def __init__(self, data):
        self.data = data
        self.modes = data["modes"]
        self.depths = data["depths"]
        self.selected = {(r["run"]["mode"], r["run"]["depth"]): r for r in data["selected"]}
        self.labels = {m: BASE_LABELS.get(m, m) for m in self.modes}
        self.colors = dict(zip(self.modes, COLORS))
        self.markers = dict(zip(self.modes, MARKERS))

    def series(self, ax, mode, x, y, *, style=None, historical=False):
        if len(x) == 0:
            return
        ax.plot(x, np.array(y, dtype=float),
                color=self.colors[mode], label=self.labels[mode], marker=self.markers[mode],
                markerfacecolor="white" if historical else self.colors[mode],
                linestyle=style or ("--" if mode == "forward" else "-"),
                markersize=3.8, linewidth=1.35)

    def legend(self, fig, *, y=.012):
        handles = [Line2D([], [], color=self.colors[m], marker=self.markers[m], label=self.labels[m],
                          linestyle="none", markersize=5) for m in self.modes]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,y),
                   ncol=len(handles), frameon=False)

    def epoch_curve(self, key, title, label, *, seed_bars=False):
        depth_count = len(self.depths)
        top_count = (depth_count + 1) // 2 if seed_bars else depth_count
        bottom_count = depth_count - top_count
        if bottom_count:
            fig = plt.figure(figsize=(3.73 * top_count, 6.4))
            grid = fig.add_gridspec(2, 2 * top_count)
            slots = [grid[0, 2*i:2*i+2] for i in range(top_count)]
            offset = top_count - bottom_count
            slots.extend(grid[1, offset+2*i:offset+2*i+2] for i in range(bottom_count))
            axes = [fig.add_subplot(slots[0])]
            axes.extend(fig.add_subplot(slot, sharey=axes[0]) for slot in slots[1:])
        else:
            fig, panel_grid = plt.subplots(1, depth_count, figsize=(3.25 * depth_count, 3.65),
                                           sharey=True, squeeze=False)
            axes = list(panel_grid[0])

        for index, (ax, depth) in enumerate(zip(axes, self.depths)):
            for mode in self.modes:
                model = self.selected.get((mode, depth))
                if not model:
                    continue
                if seed_bars:
                    self.epoch_seed_series(ax, mode, model["seed_histories"], key)
                else:
                    rows = [row for row in model["history"].get("epochs", []) if key in row]
                    self.series(ax, mode, [p["epoch"] for p in rows], [p[key] for p in rows])
            ax.set(title=f"{depth} layers", xlabel="epoch")
            if seed_bars:
                ax.set_xticks(self.data.get("epoch_ticks", (5, 10, 15, 20)))
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=.25)
            ax.set_axisbelow(True)
            if index == 0 or (bottom_count and index == top_count):
                ax.set_ylabel(label)
            else:
                ax.tick_params(axis="y", labelleft=False)
        fig.suptitle(title, fontsize=12, y=.984)
        if seed_bars:
            self.legend(fig, y=.061)
            fig.text(.5, .035, self.data.get("accuracy_note", "Mean ± sample SD for settings with at least three seeds."),
                     ha="center", fontsize=9.5)
            fig.tight_layout(rect=(0, .115, 1, .943), h_pad=1.35, w_pad=1.2)
        else:
            self.legend(fig)
            fig.tight_layout(rect=(0, .095, 1, .94))
        return fig

    def epoch_seed_series(self, ax, mode, histories, key):
        values = defaultdict(list)
        for h in histories:
            for row in h.get("epochs", []):
                if key in row:
                    values[row["epoch"]].append(row[key])
        if not values:
            return
        epochs = sorted(values)
        centers = [mean(values[e]) for e in epochs]
        bars = [(e, center, np.std(values[e], ddof=1))
                for e, center in zip(epochs, centers) if len(values[e]) >= 3]
        if bars:
            x, y, err = zip(*bars)
            ax.errorbar(x, y, yerr=err, fmt="none", ecolor=self.colors[mode], alpha=.52,
                        elinewidth=.85, capsize=1.6, capthick=.75)
        self.series(ax, mode, epochs, centers, style="-." if mode == "forward_rescaled" else None)

    def gradients(self):
        epochs = self.data["gradient_epochs"]
        fig, axes = plt.subplots(len(self.depths), len(epochs),
                                 figsize=(12.2, 2.3 * len(self.depths) + .5),
                                 sharey="row", squeeze=False)
        for i, depth in enumerate(self.depths):
            for j, epoch in enumerate(epochs):
                ax = axes[i,j]
                for mode in self.modes:
                    model = self.selected.get((mode, depth))
                    y = model["snapshot"].get("gradients", {}).get(str(epoch)) if model else None
                    if y is not None:
                        self.series(ax, mode, range(depth), y)
                ax.set_yscale("log")
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.grid(alpha=.25)
                if i == 0:
                    ax.set_title(f"Epoch {epoch}")
                if j == 0:
                    ax.set_ylabel(f"{depth} layers\nGradient norm")
                if i == len(self.depths) - 1:
                    ax.set_xlabel("layer")
        fig.suptitle("Activation-gradient norms by layer")
        self.legend(fig)
        fig.tight_layout(rect=(0,.04,1,.965))
        return fig

    def condition_number(self):
        fig, axes = plt.subplots(len(self.depths), 2, figsize=(9.2, 2.25 * len(self.depths) + .7),
                                 sharey="row", squeeze=False)
        for i, depth in enumerate(self.depths):
            for j, position in enumerate(("first", "last")):
                ax = axes[i,j]
                for mode in self.modes:
                    model = self.selected.get((mode, depth))
                    y = model["snapshot"].get("condition", {}).get(position) if model else None
                    if y is not None:
                        self.series(ax, mode, range(1,depth), y)
                ax.set_yscale("log")
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.grid(alpha=.25)
                if i == 0:
                    ax.set_title(f"{position.capitalize()} logged step")
                if j == 0:
                    ax.set_ylabel(f"{depth} layers\nCondition number")
                if i == len(self.depths)-1:
                    ax.set_xlabel("interlayer Jacobian")
        fig.suptitle("Interlayer Jacobian condition numbers")
        self.legend(fig)
        fig.tight_layout(rect=(0,.04,1,.965))
        return fig

    def entropy(self):
        arrays = {}
        for key, model in self.selected.items():
            s = model["snapshot"]
            if s.get("steps"):
                h = np.asarray(s["entropy"], dtype=float).T
                if np.isfinite(h).any():
                    arrays[key] = (s["steps"], h)
        values = [h[np.isfinite(h)] for _, h in arrays.values()]
        vmin = min((v.min() for v in values), default=0)
        vmax = max((v.max() for v in values), default=1)
        fig, axes = plt.subplots(len(self.modes),len(self.depths),
                                 figsize=(3.08 * len(self.depths)+.8, 2.04 * len(self.modes)+.75),
                                 squeeze=False)
        last = None
        for i, mode in enumerate(self.modes):
            for j, depth in enumerate(self.depths):
                ax = axes[i,j]
                if (mode,depth) in arrays:
                    steps, h = arrays[mode,depth]
                    if len(steps) > 1:
                        bins = [steps[0], *((np.array(steps[1:])+steps[:-1])/2), steps[-1]]
                    else:
                        bins = [steps[0], steps[0]+1]
                    last = ax.pcolormesh(bins, np.arange(.5,depth+.5), h,
                                          vmin=vmin, vmax=vmax, cmap="viridis", rasterized=True)
                    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
                else:
                    ax.set(xticks=[],yticks=[])
                    ax.text(.5,.5,"No spectra",ha="center",va="center",transform=ax.transAxes,color=".4")
                if i == 0:
                    ax.set_title(f"{depth} layers")
                if j == 0:
                    ax.set_ylabel(f"{self.labels[mode]}\nlayer")
                if i == len(self.modes)-1:
                    ax.set_xlabel("training step")
        fig.suptitle("Jacobian spectral entropy by layer and training step")
        fig.tight_layout(rect=(0,.015,.92,.965))
        if last is not None:
            cax = fig.add_axes((.937,.17,.012,.66))
            fig.colorbar(last,cax=cax,label="spectral entropy")
        return fig

    def learning_rates(self):
        panels = self.data["lr_depths"]
        historical = {(r["mode"],r["depth"],r["lr"]):r["metrics"] for r in self.data["historical"]}
        current = {
            (seeds[0]["mode"], seeds[0]["depth"], seeds[0]["lr"]):
            {key: mean(r["metrics"][key] for r in seeds) for key in seeds[0]["metrics"]}
            for seeds in self.data["cells"]
        }
        cols = [("train/acc","train accuracy"),("test/acc","test accuracy"),("train/loss","train loss")]
        show_paper = any(d in panels for _, d, _ in historical)
        rates = sorted({lr for records in (historical,current) for _,d,lr in records if d in panels})
        fig, axes = plt.subplots(3,len(panels),figsize=(3.45 * len(panels),7.9),sharey="row",squeeze=False)
        for j, depth in enumerate(panels):
            for i, (metric,label) in enumerate(cols):
                ax = axes[i,j]
                for mode in self.modes:
                    for points, old in ((historical,True),(current,False)):
                        xs = [lr for lr in rates if (mode,depth,lr) in points]
                        self.series(ax,mode,xs,[points[mode,depth,lr][metric] for lr in xs],
                                    style="--" if old else "-",historical=old)
                ax.set_xscale("log")
                ax.xaxis.set_minor_formatter(NullFormatter())
                if rates:
                    ax.set_xlim(rates[0]/1.33,rates[-1]*1.33)
                    ax.set_xticks(rates, labels=[f"{lr:g}" for lr in rates])
                ax.grid(alpha=.25)
                if i == 0:
                    ax.set_title(f"{depth} layers")
                if i == 2:
                    ax.set_xlabel("learning rate")
                if j == 0:
                    ax.set_ylabel(label)
        fig.suptitle(self.data.get("lr_title", "CIFAR-10 learning-rate results"))
        if show_paper:
            modes = [Line2D([], [], color=self.colors[m], marker=self.markers[m], label=self.labels[m],
                            linestyle="none", markersize=5) for m in self.modes]
            fig.legend(handles=modes,loc="lower center",bbox_to_anchor=(.5,.071),
                       ncol=len(modes),frameon=False)
            period = [
                Line2D([], [], color=".25", marker="o", markerfacecolor="white", linestyle="--",label="10 epochs"),
                Line2D([], [], color=".25", marker="o", linestyle="-",label="20 epochs"),
            ]
            fig.legend(handles=period,loc="lower center",bbox_to_anchor=(.5,.037),ncol=2,frameon=False)
            fig.text(.5,.021,"Points at 10 epochs were digitized. Points at 20 epochs average completed seeds.",
                     ha="center",fontsize=9)
        else:
            note = self.data.get("lr_note")
            self.legend(fig, y=.045 if note else .012)
            if note:
                fig.text(.5, .022, note, ha="center", fontsize=9)
        bottom = .12 if show_paper else .086 if self.data.get("lr_note") else .062
        fig.tight_layout(rect=(0,bottom,1,.95))
        return fig

    def shatter(self):
        steps, lags = self.data["probe_steps"], self.data["lags"]

        def means(model, step):
            records = [v for h in model["seed_histories"] if (v := h.get("probes", {}).get(str(step))) is not None]
            return np.mean(records, axis=0) if records else None

        # Prefer the paper's depth-32 lag panel when all modes have measurements.
        lag_depth = max(self.depths, key=lambda d: (
            sum((model := self.selected.get((m,d))) is not None
                and all(means(model,s) is not None for s in steps) for m in self.modes),
            d == 32, d,
        ))
        fig, axes = plt.subplots(2,2,figsize=(11.8,7.3),sharex="col",sharey=True)
        for row, step in enumerate(steps):
            for col, ax in enumerate(axes[row]):
                for mode in self.modes:
                    if col == 0:
                        pairs = [(d, v[0]) for d in self.depths
                                 if (model := self.selected.get((mode,d))) and (v := means(model,step)) is not None]
                        if pairs:
                            x, y = zip(*pairs)
                            self.series(ax,mode,x,y)
                    elif (model := self.selected.get((mode,lag_depth))) and (v := means(model,step)) is not None:
                        self.series(ax,mode,lags,v)
                ax.axhline(0,color=".55",linewidth=.8,linestyle=":")
                ax.grid(alpha=.22)
                ax.set_title("At initialization" if step == 0 else f"At training step {step:,}", fontsize=11)
                if col == 0:
                    ax.set_ylabel("Mean input-gradient cosine similarity")
                    ax.set_xticks(self.depths)
                else:
                    ax.set_xscale("log",base=2)
                    ax.set_xticks(lags,labels=[str(lag) for lag in lags])
        low = min((min(line.get_ydata()) for ax in axes.flat for line in ax.lines), default=0)
        axes[0,0].set_ylim(min(-.04, low-.02),1.025)
        axes[1,0].set_xlabel("Model depth (layers)")
        axes[1,1].set_xlabel("Separation along input path (points)")
        axes[0,0].text(.5,1.18,"Across model depths · lag 1",ha="center",transform=axes[0,0].transAxes,
                       fontsize=12,fontweight="bold")
        axes[0,1].text(.5,1.18,f"Across input separations · depth {lag_depth}",ha="center",
                       transform=axes[0,1].transAxes,fontsize=12,fontweight="bold")
        fig.suptitle("Shattered gradients in CIFAR-10 MLPs",y=.98)
        self.legend(fig)
        fig.subplots_adjust(left=.105,right=.98,bottom=.15,top=.81,hspace=.26,wspace=.15)
        return fig


def make_pdf(payload, *, pngs=None):
    report = Report(payload)
    buffer = io.BytesIO()
    pages = [
        ("1_test_acc_vs_epoch", lambda: report.epoch_curve(
            "test/acc", "Test accuracy by epoch", "test accuracy", seed_bars=True)),
    ]
    if payload.get("test_loss_available", True):
        pages.append(("1_test_loss_vs_epoch", lambda: report.epoch_curve(
            "test/loss", "Test loss by epoch", "test loss", seed_bars=True)))
    pages += [
        ("6_train_loss_vs_epoch", lambda: report.epoch_curve(
            "train/loss", "Training loss by epoch", "train loss")),
        ("2_grad_norm_vs_layer", report.gradients),
        ("3_condition_number_vs_layer", report.condition_number),
        ("4_spectral_entropy_heatmaps", report.entropy),
        (payload.get("lr_filename", "5_all_modes_lr_sweep_with_paper"), report.learning_rates),
        ("7_shattered_gradient_correlation", report.shatter),
    ]
    with PdfPages(buffer, metadata={"Title": "CIFAR-10 experiment figures"}) as pdf:
        for name, draw in pages:
            fig = draw()
            pdf.savefig(fig,bbox_inches="tight",pad_inches=.17)
            if pngs is not None:
                raster = io.BytesIO()
                fig.savefig(raster, format="png", dpi=200, bbox_inches="tight", pad_inches=.17)
                pngs[f"{name}.png"] = raster.getvalue()
            plt.close(fig)
    return buffer.getvalue()
