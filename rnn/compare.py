"""Summarize finished/in-progress runs: loss, context-position losses, gradient bias, and gradient flow.

    uv run python -m rnn.compare p1_            # all runs whose name starts with p1_
    uv run python -m rnn.compare p1_ --plot rnn/runs/p1.png
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(run: Path) -> dict:
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if l]
    evals = [r for r in rows if "val/loss" in r]
    cos = [r for r in rows if "cos/all" in r]
    diags = sorted((run / "diagnostics").glob("step_*.npz"))
    out = {"name": run.name, "step": evals[-1]["step"] if evals else 0, "evals": evals, "cos": cos}
    if evals:
        out.update(evals[-1])
        out["best_val"] = min(e["val/loss"] for e in evals)
    if cos:
        late = cos[len(cos) // 2:]  # second half of training
        out["cos_all"] = np.mean([c["cos/all"] for c in late])
        out["cos_hh"] = np.mean([c["cos/layers.0.hh.weight"] for c in late])
    if diags:
        late = diags[len(diags) // 2:]
        g = np.stack([np.load(d)["grad_norm_l0"] for d in late])  # [n, T]
        out["grad_flow"] = np.exp(np.log(g + 1e-30).mean(0))  # geometric mean over diag steps, [T]
        lags = np.load(late[-1])["lags"]
        prod = np.stack([np.load(d)["prod_sv_l0"][:, 0] for d in late])
        out["prod_lags"], out["prod_top"] = lags, np.exp(np.log(prod + 1e-30).mean(0))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument("--runs-dir", default="rnn/runs")
    p.add_argument("--plot", default="")
    a = p.parse_args()
    runs = [load(r) for r in sorted(Path(a.runs_dir).glob(a.prefix + "*")) if (r / "metrics.jsonl").exists()]
    pos_keys = [k for k in (runs[0] if runs else {}) if k.startswith("val/loss_pos")]
    hdr = f"{'run':24s} {'step':>5s} {'train':>6s} {'val':>6s} {'best':>6s} " + " ".join(
        f"{k.removeprefix('val/loss_'):>10s}" for k in pos_keys) + f" {'cos':>5s} {'cosW':>5s} {'g0/gT':>8s} {'J64':>8s}"
    print(hdr)
    for r in runs:
        if "val/loss" not in r:
            continue
        gf = r.get("grad_flow")
        j64 = r["prod_top"][list(r["prod_lags"]).index(64)] if "prod_lags" in r and 64 in r["prod_lags"] else np.nan
        print(f"{r['name']:24s} {r['step']:5d} {r['train/loss']:6.3f} {r['val/loss']:6.3f} {r['best_val']:6.3f} "
              + " ".join(f"{r.get(k, np.nan):10.3f}" for k in pos_keys)
              + f" {r.get('cos_all', np.nan):5.2f} {r.get('cos_hh', np.nan):5.2f}"
              + f" {gf[0] / gf[-1] if gf is not None else np.nan:8.1e} {j64:8.1e}")
    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 4, figsize=(22, 4.5))
        for r in runs:
            if not r["evals"]:
                continue
            ax[0].plot([e["step"] for e in r["evals"]], [e["val/loss"] for e in r["evals"]], label=r["name"])
            if r["cos"]:
                ax[1].plot([c["step"] for c in r["cos"]], [c["cos/all"] for c in r["cos"]], label=r["name"])
            if "grad_flow" in r:
                ax[2].semilogy(r["grad_flow"], label=r["name"])
                ax[3].loglog(r["prod_lags"], r["prod_top"], marker="o", ms=3, label=r["name"])
        ax[0].set(title="val loss", xlabel="step", ylim=(None, 2.3))
        ax[1].set(title="cos(modified grad, true BPTT grad)", xlabel="step")
        ax[2].set(title="‖∂L/∂h_t‖ (backward actually used), 2nd half", xlabel="t")
        ax[3].set(title="forward: top σ of ∂h_T/∂h_{T-k}", xlabel="lag k")
        for x in ax:
            x.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print("saved", a.plot)


if __name__ == "__main__":
    main()
