"""Train both RNN variants over a sweep of BPTT sequence lengths.

    uv run modal run rnn/train.py --seq-lengths 64,128,256 --modes none,forward
"""
import csv
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

import modal
import numpy as np
import torch
from torch.nn import functional as F

from rnn.data import TokenData, prepare
from rnn.models import RNN, OrthRNN
from rnn.utils import monitor


DATA_DIR = "/root/rnn/dataset"
EXPERIMENTS_DIR = "/root/rnn/experiments"
app = modal.App("182_rnn")
image = modal.Image.debian_slim().uv_pip_install("torch", "numpy", "wandb").add_local_python_source("rnn")
data_volume = modal.Volume.from_name("cs182-tinyshakespeare", create_if_missing=True)
runs_volume = modal.Volume.from_name("182-rnn-runs", create_if_missing=True)


@app.function(image=image, volumes={DATA_DIR: data_volume}, timeout=600)
def prepare_data():
    prepare(DATA_DIR)
    data_volume.commit()


@dataclass
class TrainConfig:
    mode: str = "none"
    seq_len: int = 128
    d_embed: int = 128
    d_hidden: int = 512
    n_layers: int = 1
    batch_size: int = 256  # effective batch per optimizer update
    microbatch_size: int = 128
    max_steps: int = 3000
    lr: float = 0.002
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    log_interval: int = 10
    monitor: bool = True
    eval_interval: int = 250
    eval_batches: int = 10  # each has batch_size sequences, also microbatched
    seed: int = 42
    device: str = "cuda"
    data_dir: str = DATA_DIR
    out_dir: str = EXPERIMENTS_DIR
    run_name: str = ""
    wandb: bool = False
    wandb_project: str = "182_final_project"
    wandb_group: str = ""

    def validate(self):
        for name in ("seq_len", "d_embed", "d_hidden", "n_layers", "batch_size",
                     "microbatch_size", "max_steps", "log_interval", "eval_interval", "eval_batches"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.mode not in ("none", "forward"):
            raise ValueError("mode must be 'none' or 'forward'")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if not math.isfinite(self.grad_clip) or self.grad_clip < 0:
            raise ValueError("grad_clip must be finite and nonnegative")


def backward_batch(model, x, y, microbatch_size: int, monitor_path=None) -> float:
    """Accumulate the full batch mean gradient; release each BPTT graph immediately.

    Project once, use detached leaf copies in each microbatch, then apply the
    chain rule through the projections once with their accumulated gradients.
    This is the same gradient as a single full-batch backward, up to rounding.
    The caller zeros gradients and performs the optimizer step.
    """
    weights = model.effective_weights()
    cached = ({name: w.detach().requires_grad_() for name, w in weights.items()}
              if model.orthogonalized else weights)
    measurements = {}
    device = model.embed.weight.device
    total_loss = torch.zeros((), device=device, dtype=model.embed.weight.dtype)
    for start in range(0, len(x), microbatch_size):
        xb = x[start:start + microbatch_size].to(device)
        yb = y[start:start + microbatch_size].to(device)
        logits = model(xb, cached, record=monitor_path is not None)
        loss = F.cross_entropy(logits.flatten(0, 1), yb.flatten(), reduction="sum") / y.numel()
        loss.backward()
        if monitor_path is not None:
            monitor.record(model, cached, measurements, include_spectra=start == 0)
        model.activations = []
        total_loss += loss.detach()
        del logits, loss
    if model.orthogonalized:
        torch.autograd.backward(tuple(weights.values()), tuple(w.grad for w in cached.values()))
    if monitor_path is not None:
        monitor.save(measurements, monitor_path)
    return total_loss.item()


@torch.no_grad()
def evaluate(model, data, cfg):
    model.eval()
    rng = np.random.default_rng(cfg.seed + 1)  # identical windows on every evaluation
    weights = model.effective_weights()
    loss_sum = torch.zeros((), device=cfg.device)
    correct = torch.zeros((), device=cfg.device)
    count = 0
    for _ in range(cfg.eval_batches):
        x, y = data.batch("val", cfg.batch_size, cfg.seq_len, rng)
        for start in range(0, len(x), cfg.microbatch_size):
            xb = x[start:start + cfg.microbatch_size].to(cfg.device)
            yb = y[start:start + cfg.microbatch_size].to(cfg.device)
            logits = model(xb, weights)
            loss_sum += F.cross_entropy(logits.flatten(0, 1), yb.flatten(), reduction="sum")
            correct += (logits.argmax(-1) == yb).sum()
            count += yb.numel()
    loss = loss_sum.item() / count
    return {"val_loss": loss, "val_perplexity": math.exp(loss), "val_accuracy": correct.item() / count}


@app.function(image=image, gpu="T4", timeout=24 * 60 * 60,
              secrets=[modal.Secret.from_name("wandb-secret")],
              volumes={DATA_DIR: data_volume, EXPERIMENTS_DIR: runs_volume})
def train(config: dict) -> dict:
    cfg = TrainConfig(**{**config, "device": "cuda", "data_dir": DATA_DIR, "out_dir": EXPERIMENTS_DIR})
    cfg.validate()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    data = TokenData(cfg.data_dir)
    for split in data.splits:
        if cfg.seq_len >= len(data.splits[split]):
            raise ValueError(f"seq_len is too large for {split}")
    name = cfg.run_name or f"{cfg.mode}_T{cfg.seq_len}_{uuid4().hex[:8]}"
    out = Path(cfg.out_dir) / name
    out.mkdir(parents=True, exist_ok=False)  # never silently overwrite another run
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (out / "vocab.json").write_text(json.dumps(data.chars))
    model_type = OrthRNN if cfg.mode == "forward" else RNN
    model = model_type(data.vocab_size, cfg.d_embed, cfg.d_hidden, cfg.n_layers).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    run = None
    if cfg.wandb:
        import wandb
        run = wandb.init(project=cfg.wandb_project, name=name, group=cfg.wandb_group or None,
                         config=asdict(cfg), dir=str(out))
    fields = ["step", "tokens", "train_loss", "grad_norm", "train_seconds", "tokens_per_sec",
              "val_loss", "val_perplexity", "val_accuracy", "jacobians_path"]
    train_seconds = 0.0
    best_loss = float("inf")
    completed = False
    try:
        with (out / "metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for step in range(1, cfg.max_steps + 1):
                model.train()
                start = time.perf_counter()
                x, y = data.batch("train", cfg.batch_size, cfg.seq_len, rng)
                optimizer.zero_grad(set_to_none=True)
                is_eval = step % cfg.eval_interval == 0 or step == cfg.max_steps
                is_log = step == 1 or step % cfg.log_interval == 0 or is_eval
                path = out / "jacobians" / f"step_{step:06d}.npz" if cfg.monitor and is_log else None
                loss = backward_batch(model, x, y, cfg.microbatch_size, monitor_path=path)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip or float("inf"),
                                                     error_if_nonfinite=True).item()
                optimizer.step()
                if torch.device(cfg.device).type == "cuda":
                    torch.cuda.synchronize(cfg.device)
                train_seconds += time.perf_counter() - start
                tokens = step * cfg.batch_size * cfg.seq_len
                row = dict(step=step, tokens=tokens, train_loss=loss, grad_norm=norm,
                           train_seconds=train_seconds, tokens_per_sec=tokens / train_seconds)
                if path is not None:
                    row["jacobians_path"] = str(path.relative_to(out))
                if is_eval:
                    row.update(evaluate(model, data, cfg))
                    checkpoint = dict(config=asdict(cfg), model=model.state_dict(),
                                      optimizer=optimizer.state_dict(), step=step, chars=data.chars)
                    torch.save(checkpoint, out / "last.pt")
                    if row["val_loss"] < best_loss:
                        best_loss = row["val_loss"]
                        torch.save(checkpoint, out / "best.pt")
                if is_log:
                    writer.writerow(row)
                    f.flush()
                    if run is not None:
                        run.log(row, step=step)
                    print(f"{name} step {step}: loss={loss:.4f}" +
                          (f" val={row['val_loss']:.4f}" if is_eval else ""), flush=True)
        completed = True
        return {"run": name, "out_dir": str(out), **row}
    finally:
        if run is not None:
            run.finish(exit_code=0 if completed else 1)
        runs_volume.commit()


@app.local_entrypoint()
def main(seq_lengths: str = "64,128,256", modes: str = "none,forward", max_steps: int = 3000,
         batch_size: int = 256, microbatch_size: int = 128, d_embed: int = 128,
         d_hidden: int = 512, n_layers: int = 1, lr: float = 0.002, weight_decay: float = 0.0,
         grad_clip: float = 1.0, log_interval: int = 10, monitor: bool = True,
         eval_interval: int = 250, eval_batches: int = 10, seed: int = 42,
         wandb: bool = False, wandb_project: str = "182_final_project"):
    """Prepare data on Modal, then dispatch the sequence-length/model sweep."""
    group = uuid4().hex[:8]
    base = TrainConfig(max_steps=max_steps, batch_size=batch_size, microbatch_size=microbatch_size,
                       d_embed=d_embed, d_hidden=d_hidden, n_layers=n_layers, lr=lr,
                       weight_decay=weight_decay, grad_clip=grad_clip, log_interval=log_interval,
                       monitor=monitor, eval_interval=eval_interval, eval_batches=eval_batches,
                       seed=seed, wandb=wandb, wandb_project=wandb_project, wandb_group=group)
    configs = [replace(base, seq_len=int(length), mode=mode.strip(),
                       run_name=f"{mode.strip()}_T{int(length)}_{group}")
               for length in seq_lengths.split(",") for mode in modes.split(",")]
    for cfg in configs:
        cfg.validate()
    prepare_data.remote()
    for result in train.map([asdict(cfg) for cfg in configs]):
        print(result)
