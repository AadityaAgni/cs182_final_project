"""Build the CIFAR-10 figure report from W&B and Modal checkpoints."""
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import modal

PROJECT = "aniketht-university-of-california-berkeley/182_final_project"
SINCE = "2026-12-07T06:52:20Z"
MODES = ("none", "forward", "backward", "residual", "forward_rescaled")
RESIDUAL_GROUP = "residual-post-relu-20261212"
RESIDUAL_RATES = {2: .03, 4: .03, 8: .01, 16: .01, 32: .003, 64: .0003}
EPOCHS = 20
METRICS = ("train/acc", "test/acc", "train/loss", "test/loss")
LAGS = (1, 2, 4, 8, 16, 32)
PROBE_STEPS = (0, 7800)
GRADIENT_EPOCHS = (0, 1, 5, 10)
FIGURES = Path("regenerated_plots")
PAPER_RATES = FIGURES / "current_runs" / "paper_lr_digitized.csv"
CACHE = FIGURES / ".experiment_report_cache.json"

app = modal.App("cs182-experiment-report")
image = (
    modal.Image.debian_slim()
    .uv_pip_install("wandb==0.31.2", "matplotlib>=3.10.9", "numpy")
    .add_local_file(Path(__file__).with_name("experiment_report_figures.py"), "/root/experiment_report_figures.py")
)
secret = modal.Secret.from_name("wandb-secret")
volume = modal.Volume.from_name("182-checkpoints").with_mount_options(read_only=True)


@app.function(image=image, secrets=[secret], volumes={"/checkpoints": volume}, timeout=300)
def catalog(project: str, extra_ids: list[str], extra_label: str, residual_group: str = RESIDUAL_GROUP) -> list[dict]:
    import math

    import wandb

    api = wandb.Api(timeout=30)
    groups = ["final", "fr-lr-sweep"]
    if residual_group:
        groups.append(residual_group)
    filters = {"group": {"$in": groups}, "createdAt": {"$gte": SINCE}}
    fixed_rates = {
        "none": (.01, .01, .01, .01, .003),
        "forward": (.03, .03, .03, .01, .003),
        "backward": (.03, .03, .01, .003, .003),
        "residual": (.01, .01, .01, .01, .003),
    }
    fixed = {(m, d): lr for m, rates in fixed_rates.items() for d, lr in zip((4, 8, 16, 32, 64), rates)}

    def entry(run, mode, custom=False):
        cfg = run.config
        stats = run.summary
        metrics = {key: stats.get(key) for key in METRICS}
        if (run.state != "finished" or stats.get("epoch") != EPOCHS or stats.get("diverged")
                or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in metrics.values())):
            if custom:
                print(f"Skipping {run.id}: incomplete, diverged, or missing finite epoch-{EPOCHS} metrics.", flush=True)
            return None
        depth, lr, seed = (cfg.get(key) for key in ("num_layers", "lr", "seed"))
        if not isinstance(depth, int) or depth < 2 or not isinstance(lr, (int, float)) or lr <= 0 or not math.isfinite(lr):
            raise ValueError(f"{run.id}: W&B config needs num_layers >= 2 and a positive learning rate.")
        if not isinstance(seed, int):
            raise ValueError(f"{run.id}: W&B config needs an integer seed.")
        return {
            "id": run.id, "mode": mode, "depth": depth, "lr": lr, "seed": seed,
            "created": run.created_at, "group": run.group, "metrics": metrics,
            "steps_per_epoch": cfg.get("steps_per_epoch") or math.ceil(50_000 / cfg.get("batch_size", 128)),
            "jacobian_every": cfg.get("jacobian_every", 50),
        }

    records = []
    for run in api.runs(project, filters=filters):
        cfg = run.config
        mode = cfg.get("method") or cfg.get("mode") or ("residual" if "residuals" in cfg else None)
        if residual_group and run.group == residual_group:
            include = (mode == "residual" and RESIDUAL_RATES.get(cfg.get("num_layers")) == cfg.get("lr")
                       and cfg.get("residual_addition") == "post_relu" and cfg.get("activation_recording") == "block_output")
        elif mode == "residual" and residual_group:
            include = False
        elif mode == "forward_rescaled":
            include = (run.group == "fr-lr-sweep" and cfg.get("seed") == 0)
        else:
            include = run.group == "final" and (mode, cfg.get("num_layers")) in fixed and (
                fixed[mode, cfg["num_layers"]] == cfg.get("lr")
            )
        if include and (row := entry(run, mode)):
            records.append(row)
    if residual_group:
        qualified = [row for row in records if row["group"] == residual_group]
        expected = {(depth, seed) for depth in RESIDUAL_RATES for seed in (0, 1, 2)}
        actual = {(row["depth"], row["seed"]) for row in qualified}
        if actual != expected:
            raise ValueError(f"{residual_group}: missing residual configurations {sorted(expected - actual)}.")
        for row in qualified:
            folder = Path("/checkpoints") / row["id"]
            if not all((folder / f"epoch_{e}.pt").is_file() for e in (5, 10, 15, 20)):
                raise ValueError(f"{row['id']}: incomplete residual checkpoints.")
            steps = range(0, EPOCHS * row["steps_per_epoch"], row["jacobian_every"])
            observed = {path.name for path in (folder / "jacobians").glob("step_*.npz")}
            if observed != {f"step_{step:06d}.npz" for step in steps}:
                raise ValueError(f"{row['id']}: incomplete residual Jacobian spectra.")
    for run_id in extra_ids:
        run = api.run(f"{project}/{run_id}")
        if row := entry(run, extra_label, custom=True):
            records.append(row)
    if extra_ids and not any(row["mode"] == extra_label for row in records):
        raise ValueError(f"No supplied runs for {extra_label!r} have complete epoch-{EPOCHS} metrics.")
    return records


@app.function(image=image, secrets=[secret], timeout=1200, cpu=2)
def histories(project: str, runs: list[dict], *, metrics=METRICS, probe_steps=PROBE_STEPS, epoch_count=EPOCHS) -> dict:
    from concurrent.futures import ThreadPoolExecutor
    import math

    import wandb

    api = wandb.Api(timeout=35)
    probe_keys = [f"shatter/x/lag{lag}" for lag in LAGS]

    def read(run):
        run_id = run["id"]
        obj = api.run(f"{project}/{run_id}")
        expected = {step + step // run["steps_per_epoch"]: step for step in probe_steps}
        epochs, probes = {}, {}
        for row in obj.scan_history(keys=["epoch", *metrics], page_size=8000):
            if row.get("epoch") is not None:
                values = {k: row[k] for k in metrics
                          if isinstance(row.get(k), (int, float)) and math.isfinite(row[k])}
                if values:
                    epochs[int(row["epoch"])] = values
        for idx, step in expected.items():
            for row in obj.scan_history(keys=["_step", *probe_keys], min_step=idx, max_step=idx + 1):
                values = [row.get(key) for key in probe_keys]
                if all(isinstance(v, (int, float)) and math.isfinite(v) and abs(v) <= 1.00001 for v in values):
                    probes[str(step)] = values
        if sorted(epochs) != list(range(1, epoch_count + 1)):
            print(f"{run_id}: available epoch metrics {sorted(epochs)}.", flush=True)
        if len(probes) != len(probe_steps):
            print(f"{run_id}: available shattered-gradient steps {', '.join(probes) or 'none'}.", flush=True)
        return run_id, {
            "epochs": [dict(epoch=e, **epochs[e]) for e in sorted(epochs)],
            "probes": probes,
            "metrics": list(metrics),
        }

    if not runs:
        return {}
    print(f"Reading W&B history for {len(runs)} runs.", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(pool.map(read, runs))


@app.function(image=image, volumes={"/checkpoints": volume}, timeout=1200, cpu=1, max_containers=12)
def snapshot(run: dict, gradient_epochs=GRADIENT_EPOCHS) -> dict:
    folder = Path("/checkpoints") / run["id"] / "jacobians"
    files = [(int(path.stem.removeprefix("step_")), path) for path in sorted(folder.glob("step_*.npz"))]
    return summarize_snapshots(run, files, Path.read_bytes, gradient_epochs)


def summarize_snapshots(run, files, read_bytes, gradient_epochs):
    import io

    import numpy as np

    depth, interval = run["depth"], run["jacobian_every"]
    if not files:
        print(f"{run['id']}: no Jacobian archives.", flush=True)
        return {}
    if interval and any(step % interval for step, _ in files):
        # residual_main.py used W&B's step in archive names; remove the epoch-summary increments.
        normalized = [(step - step // (run["steps_per_epoch"] + 1), p) for step, p in files]
        if all(step % interval == 0 for step, _ in normalized):
            files = normalized

    used_for_gradient = {}
    for epoch in gradient_epochs:
        desired = epoch * run["steps_per_epoch"]
        if desired <= files[-1][0] + interval:
            step, _ = min(files, key=lambda pair: abs(pair[0] - desired))
            used_for_gradient.setdefault(step, []).append(epoch)

    steps, spectral_entropy, condition, gradient_norms = [], [], {}, {}
    edges = [f"layer_{i}_to_{i+1}" for i in range(depth - 1)]
    grad_keys = [f"grad_norms_{i}_{i+1}" for i in range(depth)]
    for step, path in files:
        with np.load(io.BytesIO(read_bytes(path)), allow_pickle=False) as data:
            if step in used_for_gradient and all(k in data for k in grad_keys):
                norms = [float(data[k]) for k in grad_keys]
                for epoch in used_for_gradient[step]:
                    gradient_norms[str(epoch)] = [v if np.isfinite(v) and v > 0 else None for v in norms]
            if not all(k in data for k in edges):
                continue
            values = np.stack([data[k] for k in edges])
        if not np.isfinite(values).all() or np.any(values < 0):
            print(f"{run['id']}: skipping invalid spectrum at step {step}.", flush=True)
            continue

        # Same spectrum definitions as viz/paper_plots.py at commit 1c3ab799.
        largest = values.max(axis=-1)
        smallest = np.where(values > 1e-5 * largest[:, None], values, np.inf).min(axis=-1)
        ratios = largest / smallest
        current = [float(v) if v > 0 else None for v in ratios]
        condition.setdefault("first", current)
        condition["last"] = current
        totals = values.sum(axis=-1, keepdims=True)
        probs = np.divide(values, totals, out=np.zeros_like(values), where=totals > 0)
        entropy = -(probs * np.log(np.where(probs > 0, probs, 1))).sum(axis=-1)
        spectral_entropy.append([float(v) if active else None for v, active in zip(entropy, totals[:, 0] > 0)])
        steps.append(step)
    print(f"{run['id']}: {len(steps)} Jacobian snapshots.", flush=True)
    return {"steps": steps, "entropy": spectral_entropy, "condition": condition, "gradients": gradient_norms}


@app.function(image=image, timeout=180)
def render(payload: dict, include_pngs: bool = False) -> tuple[bytes, dict[str, bytes]]:
    from experiment_report_figures import make_pdf

    pngs = {}
    return make_pdf(payload, pngs=pngs if include_pngs else None), pngs


def choose_runs(records):
    """Count each seed once, preferring final over sweep if a setting was run twice."""
    from collections import defaultdict
    from statistics import mean

    cells = defaultdict(dict)
    for row in sorted(records, key=lambda r: (r["group"] != "final", r["created"], r["id"])):
        cells[row["mode"], row["depth"], row["lr"]].setdefault(row["seed"], row)
    winners = {}
    for key, seeds in cells.items():
        score = (mean(r["metrics"]["test/acc"] for r in seeds.values()), -key[2])
        if key[:2] not in winners or score > winners[key[:2]][0]:
            winners[key[:2]] = (score, seeds)
    return cells, [seeds for _, seeds in winners.values()]


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def history_key(project, run):
    return f"{project}/{run['id']}"


def load_cache(path):
    if not path.is_file():
        return {"version": 1, "histories": {}, "snapshots": {}}
    data = json.loads(path.read_text())
    if data.get("version") != 1:
        raise ValueError(f"Unsupported cache version in {path}; use a new --cache path.")
    return data


def read_historical(path):
    if not path or not Path(path).is_file():
        return []
    with Path(path).open(newline="") as stream:
        return [
            {"mode": r["mode"], "depth": int(r["depth"]), "lr": float(r["learning_rate"]),
             "metrics": {k: float(r[col]) for k, col in (("train/acc", "train_accuracy_approx"),
                         ("test/acc", "test_accuracy_approx"), ("train/loss", "train_loss_approx"))}}
            for r in csv.DictReader(stream)
        ]


@app.local_entrypoint()
def main(
    output: str = str(FIGURES / "experiment_report.pdf"),
    extra_mode: str = "",
    extra_runs: str = "",
    project: str = PROJECT,
    cache: str = str(CACHE),
    paper_lr_csv: str = str(PAPER_RATES),
    lr_depths: str = "2,4,8,32",
    png_dir: str = "",
    table_output: str = "",
    refresh: bool = False,
    residual_group: str = RESIDUAL_GROUP,
    selection_output: str = "",
):
    """Append W&B run IDs for an extra mode and save one figure per PDF page."""
    run_ids = list(dict.fromkeys(r.strip() for r in extra_runs.split(",") if r.strip()))
    extra_mode = extra_mode.strip()
    if bool(extra_mode) != bool(run_ids) or extra_mode in MODES:
        raise ValueError("Supply both --extra-mode (a new label) and --extra-runs (comma-separated W&B IDs).")
    lr_panels = sorted({int(d.strip()) for d in lr_depths.split(",") if d.strip()})
    if not lr_panels:
        raise ValueError("--lr-depths needs at least one depth.")

    cache_path = Path(cache)
    stored = load_cache(cache_path)
    records = catalog.remote(project, run_ids, extra_mode, residual_group)
    cells, winners = choose_runs(records)
    if not winners:
        raise ValueError("No complete runs found for this report.")
    other_depths = {row["depth"] for row in records if row["mode"] != "residual"}
    if residual_group and 2 not in other_depths:
        # Depth 2 already has a learning-rate panel and can be included there.
        winners = [seeds for seeds in winners if any(r["depth"] != 2 for r in seeds.values())]
    representatives = [seeds[min(seeds)] for seeds in winners]
    selected = {r["id"]: r for seeds in winners for r in seeds.values()}
    missing_histories = [
        r for r in selected.values()
        if refresh or stored["histories"].get(history_key(project, r), {}).get("metrics") != list(METRICS)
    ]
    missing_snapshots = list({
        r["id"]: r for r in representatives
        if refresh or history_key(project, r) not in stored["snapshots"]
    }.values())
    history_call = histories.spawn(project, missing_histories) if missing_histories else None

    try:
        if missing_snapshots:
            for index, result in enumerate(snapshot.map(missing_snapshots)):
                r = missing_snapshots[index]
                stored["snapshots"][history_key(project, r)] = result
        if history_call:
            stored["histories"].update({f"{project}/{run_id}": value for run_id, value in history_call.get().items()})
    finally:
        atomic_write(cache_path, json.dumps(stored, separators=(",", ":")).encode())

    def saved(kind, run):
        return stored[kind].get(history_key(project, run), {})

    if residual_group:
        for row in selected.values():
            if row["group"] != residual_group:
                continue
            history = saved("histories", row)
            epochs = history.get("epochs", [])
            if ([entry["epoch"] for entry in epochs] != list(range(1, EPOCHS + 1))
                    or any(not all(metric in entry for metric in METRICS) for entry in epochs)
                    or set(history.get("probes", {})) != {str(step) for step in PROBE_STEPS}):
                raise ValueError(f"{row['id']}: incomplete residual epoch metrics or probes.")
        for row in representatives:
            if row["group"] != residual_group:
                continue
            diagnostic = saved("snapshots", row)
            expected = list(range(0, EPOCHS * row["steps_per_epoch"], row["jacobian_every"]))
            if (diagnostic.get("steps") != expected
                    or set(diagnostic.get("gradients", {})) != {str(epoch) for epoch in GRADIENT_EPOCHS}):
                raise ValueError(f"{row['id']}: incomplete residual layer diagnostics.")

    display_depths = sorted({r["depth"] for r in representatives})
    if extra_mode and not any(m == extra_mode and d in lr_panels for m, d, _ in cells):
        extra_depths = sorted({r["depth"] for r in representatives if r["mode"] == extra_mode})
        print(f"Adding LR panels {extra_depths} to show the supplied mode.")
        lr_panels = sorted(set(lr_panels).union(extra_depths))

    payload = {
        "modes": [*MODES, *([extra_mode] if extra_mode else [])],
        "depths": display_depths, "lr_depths": lr_panels,
        "gradient_epochs": GRADIENT_EPOCHS, "probe_steps": PROBE_STEPS, "lags": LAGS,
        "historical": [row for row in read_historical(paper_lr_csv)
                       if not residual_group or row["mode"] != "residual"],
        "cells": [list(seeds.values()) for seeds in cells.values()],
        "selected": [
            {"run": representative, "history": saved("histories", representative),
             "snapshot": saved("snapshots", representative),
             "seed_histories": [saved("histories", r) for r in seeds.values()]}
            for representative, seeds in zip(representatives, winners)
        ],
    }
    print(f"Rendering {len(representatives)} selected mode/depth combinations.")
    pdf, pngs = render.remote(payload, bool(png_dir))
    atomic_write(Path(output), pdf)
    for name, data in pngs.items():
        atomic_write(Path(png_dir) / name, data)
    if selection_output:
        selection = {"selected": [list(seeds.values()) for seeds in winners], "cells": payload["cells"]}
        atomic_write(Path(selection_output), json.dumps(selection, indent=2).encode())
    if table_output:
        from experiment_report_table import make_table

        table = make_table(payload["modes"], display_depths, [list(seeds.values()) for seeds in winners])
        atomic_write(Path(table_output), table.encode())
    print(f"Saved {output}")
