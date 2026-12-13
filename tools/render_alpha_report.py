"""Render the twenty-epoch alpha sweep from W&B and the downloaded Modal archives."""
from collections import Counter
import json
import math
from pathlib import Path, PurePosixPath
import tarfile

import modal

from render_experiment_report import PROJECT, atomic_write, histories, image, render, secret, summarize_snapshots

GROUP = "315b531fc8734294b64b981190b5eb4d"
MODES = ("alpha_analytical", "alpha_analytical_weak", "alpha_learned", "alpha_learned_sigmoid")
DEPTHS = (4, 8, 16, 32, 64)
RATES = (3e-4, 1e-3, 3e-3)
EPOCHS = 20
METRICS = ("train/acc", "test/acc", "train/loss")
PROBE_STEPS = (0, 7800)
GRADIENT_EPOCHS = (0, 1, 5, 10)

app = modal.App("cs182-alpha-report")
app.include(histories.app)
catalog_image = image.add_local_file(Path(__file__).with_name("render_experiment_report.py"),
                                     "/root/render_experiment_report.py")


@app.function(image=catalog_image, secrets=[secret], timeout=300)
def alpha_catalog(project: str, group: str) -> list[dict]:
    import wandb

    runs = list(wandb.Api(timeout=40).runs(project, filters={"group": group}))
    records = []
    for run in runs:
        cfg = run.config
        summary = run.summary
        metrics = {key: summary.get(key) for key in METRICS}
        if (run.state != "finished" or summary.get("epoch") != EPOCHS or summary.get("diverged")
                or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in metrics.values())):
            print(f"Skipping {run.id} ({run.name}): {run.state}, epoch {summary.get('epoch')}.")
            continue
        if cfg.get("mode") not in MODES or cfg.get("num_layers") not in DEPTHS:
            continue
        records.append({
            "id": run.id, "mode": cfg["mode"], "depth": cfg["num_layers"], "lr": cfg["lr"],
            "c": cfg["c"], "metrics": metrics, "steps_per_epoch": math.ceil(50_000 / cfg["batch_size"]),
            "jacobian_every": cfg["jacobian_every"],
        })
    print(f"Found {len(records)} eligible runs from {len(runs)} W&B runs: {Counter(r['mode'] for r in records)}.")
    return records


def select_trials(records):
    cells, selected = {}, {}
    # Keep the best c at each LR, then the best LR at each mode and depth.
    for row in sorted(records, key=lambda r: (-r["metrics"]["test/acc"], r["lr"], r["c"], r["id"])):
        cell = row["mode"], row["depth"]
        selected.setdefault(cell, row)
        cells.setdefault((*cell, row["lr"]), row)
    return list(cells.values()), list(selected.values())


def read_archived_snapshot(directory, run):
    prefix = f"{run['id']}/jacobians/"
    with tarfile.open(directory / f"{run['id']}.tar", "r:") as archive:
        files = sorted(
            (int(path.stem.removeprefix("step_")), member)
            for member in archive.getmembers()
            if member.isfile() and member.name.startswith(prefix)
            and (path := PurePosixPath(member.name)).match("step_*.npz")
        )

        def read_bytes(member):
            with archive.extractfile(member) as stream:
                return stream.read()

        return summarize_snapshots(run, files, read_bytes, GRADIENT_EPOCHS)


@app.local_entrypoint()
def main(output_dir: str = "regenerated_plots/alpha_modes", project: str = PROJECT, group: str = GROUP,
         archive_dir: str = "checkpoints/modal_alpha_20"):
    directory = Path(archive_dir)
    archived = json.loads((directory / "manifest.json").read_text())
    if archived["wandb_group"] != group:
        raise ValueError("The downloaded checkpoints are from a different W&B group.")
    records = alpha_catalog.remote(project, group)
    if {r["id"] for r in records} != set(archived["runs"]):
        raise ValueError("W&B epoch-20 runs do not match the downloaded checkpoint inventory.")
    cells, selected = select_trials(records)
    expected = {(mode, depth, lr) for mode in MODES for depth in DEPTHS for lr in RATES}
    if {(r["mode"], r["depth"], r["lr"]) for r in cells} != expected:
        raise ValueError("Expected all 60 alpha mode, depth, and learning-rate combinations.")
    history_call = histories.spawn(project, selected, metrics=METRICS, probe_steps=PROBE_STEPS, epoch_count=EPOCHS)
    snapshots = [read_archived_snapshot(directory, run) for run in selected]
    history = history_call.get()
    for run, diagnostic in zip(selected, snapshots):
        run_id = run["id"]
        epochs = history[run_id]["epochs"]
        if ([row["epoch"] for row in epochs] != list(range(1, EPOCHS + 1))
                or any(epochs[-1].get(key) != value for key, value in run["metrics"].items())
                or len(history[run_id]["probes"]) != len(PROBE_STEPS)):
            raise ValueError(f"{run_id}: missing epoch metrics or shattered-gradient probes.")
        if (len(diagnostic.get("gradients", {})) != len(GRADIENT_EPOCHS)
                or not diagnostic.get("steps") or diagnostic["steps"][-1] != PROBE_STEPS[-1]):
            raise ValueError(f"{run_id}: missing Jacobian or activation-gradient diagnostics.")

    payload = {
        "modes": MODES, "depths": DEPTHS, "lr_depths": DEPTHS, "historical": [],
        "gradient_epochs": GRADIENT_EPOCHS, "probe_steps": PROBE_STEPS, "lags": (1, 2, 4, 8, 16, 32),
        "test_loss_available": False,
        "accuracy_note": "One run per mode and depth, selected by epoch-20 test accuracy.",
        "lr_title": "CIFAR-10 learning-rate results after 20 epochs", "lr_filename": "5_alpha_lr_sweep",
        "lr_note": "Each point uses the c with the highest epoch-20 test accuracy at that learning rate.",
        "cells": [[row] for row in cells],
        "selected": [
            {"run": run, "history": history[run["id"]], "seed_histories": [history[run["id"]]],
             "snapshot": diagnostic}
            for run, diagnostic in zip(selected, snapshots)
        ],
    }
    pdf, pngs = render.remote(payload, True)
    folder = Path(output_dir)
    atomic_write(folder / "alpha_mode_report.pdf", pdf)
    for name, data in pngs.items():
        atomic_write(folder / name, data)
    print(f"Saved {len(pngs)} plots and PDF in {folder}.")
