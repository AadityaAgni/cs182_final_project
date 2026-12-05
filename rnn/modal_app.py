"""Run rnn.train on Modal. Same code as local runs; only paths, device and wandb differ.

    uv run modal run rnn/modal_app.py                                   # one baseline run
    uv run modal run rnn/modal_app.py --inits default,orthogonal --optimizers adamw,sgd
    uv run modal run rnn/modal_app.py --max-steps 5000 --overrides '{"seq_len": 256}'

Outputs land in the `182-rnn-runs` volume under /<run_name>/:
    uv run modal volume get 182-rnn-runs <run_name> rnn/runs/
"""
import itertools
import json

import modal

GPU = "T4"
DATA_DIR = "/data"
RUNS_DIR = "/runs"

app = modal.App("182_rnn")
image = (
    modal.Image.debian_slim()
    .uv_pip_install("torch", "numpy", "tiktoken", "wandb")
    .add_local_python_source("rnn")
)
data_volume = modal.Volume.from_name("cs182-tinyshakespeare", create_if_missing=True)
runs_volume = modal.Volume.from_name("182-rnn-runs", create_if_missing=True)


@app.function(image=image, volumes={DATA_DIR: data_volume}, timeout=10 * 60)
def prepare_data(tokenizer: str):
    """Tokenize once (CPU) before fanning out, so GPU containers don't race to build the same files."""
    from rnn.data import prepare

    prepare(DATA_DIR, tokenizer)
    data_volume.commit()


@app.function(
    image=image,
    gpu=GPU,
    timeout=24 * 60 * 60,
    secrets=[modal.Secret.from_name("wandb-secret")],
    volumes={DATA_DIR: data_volume, RUNS_DIR: runs_volume},
)
def train_remote(overrides: dict) -> dict:
    from rnn.train import TrainConfig, train

    cfg = TrainConfig(**{**overrides, "data_dir": DATA_DIR, "out_dir": RUNS_DIR, "device": "cuda", "wandb": True})
    try:
        return train(cfg)
    finally:
        runs_volume.commit()


@app.local_entrypoint()
def main(inits: str = "default", optimizers: str = "adamw", n_layers: str = "1", max_steps: int = 3000,
         overrides: str = "{}"):
    import uuid

    base = json.loads(overrides)
    group = uuid.uuid4().hex[:8]  # shared wandb group so the whole sweep shows up together
    grid = [
        {**base, "init": init, "optimizer": opt, "n_layers": int(L), "max_steps": max_steps, "wandb_group": group,
         "run_name": f"rnn_L{L}_{opt}_{init}_{group}"}
        for init, opt, L in itertools.product(inits.split(","), optimizers.split(","), n_layers.split(","))
    ]
    prepare_data.remote(base.get("tokenizer", "char"))
    print(f"launching {len(grid)} runs in group {group}")
    for cfg, res in zip(grid, train_remote.map(grid, return_exceptions=True)):
        if isinstance(res, Exception):
            print(f"{cfg['run_name']}: FAILED -> {res!r}")
        else:
            print(f"{cfg['run_name']}: train {res['train/loss']:.4f} | val {res['val/loss']:.4f}")
