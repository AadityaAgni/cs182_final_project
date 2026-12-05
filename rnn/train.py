"""Train a tanh-RNN language model on TinyShakespeare (character-level by default, or GPT-2 BPE).

Local:
    uv run python -m rnn.train --max-steps 200 --device cuda:1
Every TrainConfig field is a --flag. `train(cfg)` is also what the Modal wrapper calls.
"""
import argparse
import dataclasses
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rnn import diagnostics
from rnn.data import CopyTask, TokenData
from rnn.model import RNNLM
from rnn.orth import OrthConfig


@dataclass
class TrainConfig:
    # data
    task: str = "shakespeare"  # shakespeare | copy (copy-memory; seq_len is set to copy_delay + 2*copy_k)
    tokenizer: str = "char"  # char | gpt2
    copy_delay: int = 100
    copy_k: int = 10
    # model
    d_embed: int = 128
    d_hidden: int = 512
    n_layers: int = 1
    dropout: float = 0.1
    init: str = "default"  # default | orthogonal
    # backward-only orthogonalization of ∂h_t/∂h_{t-1} (see rnn/orth.py)
    orth_mode: str = "none"  # none | ns | svd | eigh | rescale
    orth_spec: str = "polar"  # eigh mode spectral map: polar | ramp | power
    orth_tau: float = 0.1  # ramp: f(σ) = min(σ/τ, 1)
    orth_p: float = 0.5  # power: f(σ) = σ^p
    orth_max_gain: float = float("inf")  # rescale: per-step gain cap
    orth_every: int = 1  # orthogonalize timesteps with t % orth_every == 0
    orth_start_step: int = 0  # training step at which orthogonalization switches on
    orth_end_step: int = 0  # training step at which it switches back to plain BPTT (0 = never)
    orth_agg: str = "sum"  # sum | mean | rms: how the T-s gradient paths reaching h_s are combined
    orth_dtype: str = "float32"  # float32 | float16 | bfloat16
    ns_quintic_steps: int = 8
    ns_cubic_steps: int = 5
    # optimization
    optimizer: str = "adamw"  # adamw | sgd
    lr: float = 2e-3
    min_lr_frac: float = 0.1  # cosine decay to lr * min_lr_frac
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0  # 0 disables
    batch_size: int = 64
    seq_len: int = 256  # BPTT length
    max_steps: int = 5000
    # logging / io
    eval_interval: int = 250
    eval_batches: int = 20
    diag_interval: int = 50  # 0 disables BPTT diagnostics
    ckpt_interval: int = 0  # 0 = only save at the end
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir: str = "rnn/data"
    out_dir: str = "rnn/runs"
    run_name: str = ""  # default: derived from config + timestamp
    wandb: bool = False
    wandb_project: str = "182_final_project"
    wandb_group: str = ""
    sample_tokens: int = 200  # sample text generated at the end; 0 disables
    extra: dict = field(default_factory=dict)  # free-form tags recorded with the config


POS_BUCKETS = [(0, 8), (8, 32), (32, 128), (128, 256), (256, 1024)]


def grad_cosine(model, x, y, rng_state) -> dict[str, float]:
    """Cosine between the current (modified-backward) .grads and the true BPTT gradient on the same batch."""
    mod = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    saved = [layer.orth for layer in model.layers]
    for layer in model.layers:
        layer.orth = OrthConfig()
    torch.cuda.set_rng_state(rng_state, x.device) if x.is_cuda else torch.set_rng_state(rng_state)
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(x)[0].flatten(0, 1), y.flatten()).backward()
    for layer, o in zip(model.layers, saved):
        layer.orth = o
    out, dots, n1, n2 = {}, 0.0, 0.0, 0.0
    for n, p in model.named_parameters():
        a, b = mod[n].flatten(), p.grad.flatten()
        dots, n1, n2 = dots + (a @ b).item(), n1 + (a @ a).item(), n2 + (b @ b).item()
        if "hh" in n or "ih.weight" in n:
            out[f"cos/{n}"] = F.cosine_similarity(a, b, dim=0).item()
        p.grad = mod[n]
    out["cos/all"] = dots / (n1 * n2) ** 0.5
    out["cos/norm_ratio"] = (n1 / n2) ** 0.5
    return out


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


def make_optimizer(model, cfg: TrainConfig):
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "embed" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "embed" not in n)]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.99))
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=0.9)
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


@torch.no_grad()
def evaluate(model, data, cfg, rng) -> dict[str, float]:
    model.eval()
    out = {}
    for split in ("train", "val"):
        pos = torch.zeros(cfg.seq_len, device=cfg.device)  # mean loss at each position in the window
        for _ in range(cfg.eval_batches):
            x, y = data.batch(split, cfg.batch_size, cfg.seq_len, rng)
            logits = model(x)[0]
            pos += F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(0) / cfg.eval_batches
        out[f"{split}/loss"] = pos.mean().item()
        if isinstance(data, CopyTask) and split == "val":  # accuracy on the K recalled symbols
            k = data.k
            out["val/recall_loss"] = pos[-k:].mean().item()
            out["val/recall_acc"] = (logits[:, -k:].argmax(-1) == y[:, -k:]).float().mean().item()
        if split == "val":  # how much the model gains from longer context
            for a, b in POS_BUCKETS:
                if a < cfg.seq_len:
                    out[f"val/loss_pos{a}-{b}"] = pos[a:b].mean().item()
    model.train()
    return out


def train(cfg: TrainConfig) -> dict:
    torch.manual_seed(cfg.seed)
    rng, eval_rng_seed = np.random.default_rng(cfg.seed), cfg.seed + 1
    name = cfg.run_name or f"rnn_{cfg.tokenizer}_L{cfg.n_layers}_h{cfg.d_hidden}_{cfg.optimizer}_{cfg.init}_orth-{cfg.orth_mode}-{cfg.orth_agg}_{time.strftime('%Y%m%d-%H%M%S')}"
    out = Path(cfg.out_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    if cfg.task == "copy":
        data = CopyTask(cfg.copy_delay, cfg.copy_k, device=cfg.device)
        cfg.seq_len, cfg.sample_tokens = data.seq_len, 0
        print(f"copy task: delay {cfg.copy_delay}, T={data.seq_len}, memoryless loss {data.baseline_loss:.4f}")
    else:
        data = TokenData(cfg.data_dir, cfg.tokenizer, cfg.device)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
    model = RNNLM(data.vocab_size, cfg.d_embed, cfg.d_hidden, cfg.n_layers, cfg.dropout, cfg.init).to(cfg.device)
    opt = make_optimizer(model, cfg)
    orth = OrthConfig(cfg.orth_mode, cfg.orth_spec, cfg.orth_tau, cfg.orth_p, cfg.orth_max_gain, cfg.orth_every,
                      cfg.ns_quintic_steps, cfg.ns_cubic_steps, cfg.orth_agg, cfg.orth_dtype)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"run {name}: {n_params / 1e6:.2f}M params on {cfg.device} -> {out}")

    run = None
    if cfg.wandb:
        import wandb

        run = wandb.init(project=cfg.wandb_project, name=name, group=cfg.wandb_group or None,
                         config=dataclasses.asdict(cfg))
    metrics_file = (out / "metrics.jsonl").open("a")

    def log(row: dict):
        metrics_file.write(json.dumps(row) + "\n")
        metrics_file.flush()
        if run is not None:
            run.log(row, step=row["step"])

    t0, tokens = time.time(), 0
    for step in range(cfg.max_steps + 1):
        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            ev = evaluate(model, data, cfg, np.random.default_rng(eval_rng_seed))  # same eval batches every time
            log({"step": step, **ev})
            extra = f" | recall acc {ev['val/recall_acc']:.3f}" if "val/recall_acc" in ev else ""
            print(f"step {step:5d} | train {ev['train/loss']:.4f} | val {ev['val/loss']:.4f}{extra}")
        if step == cfg.max_steps:
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        if step == cfg.orth_start_step:
            for layer in model.layers:
                layer.orth = orth
        if cfg.orth_end_step and step == cfg.orth_end_step:
            for layer in model.layers:
                layer.orth = OrthConfig()
        x, y = data.batch("train", cfg.batch_size, cfg.seq_len, rng)
        diag_step = cfg.diag_interval > 0 and step % cfg.diag_interval == 0
        orth_on = cfg.orth_mode != "none" and step >= cfg.orth_start_step and not (
            cfg.orth_end_step and step >= cfg.orth_end_step)
        if diag_step and orth_on:
            rng_state = torch.cuda.get_rng_state(x.device) if x.is_cuda else torch.get_rng_state()
        logits, _ = model(x, record=diag_step)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())

        opt.zero_grad(set_to_none=True)
        if diag_step:
            diagnostics.retain_hidden_grads(model)
        loss.backward()
        if diag_step:
            path = diagnostics.save(diagnostics.collect(model), out / "diagnostics" / f"step_{step:06d}.npz")
        model.hidden_states = []
        if diag_step and orth_on:
            log({"step": step, **grad_cosine(model, x, y, rng_state)})
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip if cfg.grad_clip > 0 else float("inf"))
        opt.step()

        tokens += x.numel()
        if step % 10 == 0:
            dt = time.time() - t0
            log({"step": step, "train/loss_step": loss.item(), "train/grad_norm": grad_norm.item(),
                 "lr": opt.param_groups[0]["lr"], "tokens_per_sec": tokens / dt})
            t0, tokens = time.time(), 0

    torch.save({"config": dataclasses.asdict(cfg), "model": model.state_dict(), "step": cfg.max_steps},
               out / "final.pt")
    result = {"run": name, "out_dir": str(out), **ev}
    if cfg.sample_tokens > 0:
        enc = data.tokenizer
        model.eval()
        start = torch.tensor([enc.encode("\n")], device=cfg.device)
        sample = enc.decode(model.generate(start, cfg.sample_tokens)[0].tolist())
        (out / "sample.txt").write_text(sample)
        print("---- sample ----\n" + sample + "\n----------------")
        result["sample"] = sample
    metrics_file.close()
    if run is not None:
        run.summary.update({k: v for k, v in result.items() if k != "sample"})
        run.finish()
    return result


def parse_args(argv=None) -> TrainConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(TrainConfig):
        if f.name == "extra":
            continue
        flag = "--" + f.name.replace("_", "-")
        if f.type in (bool, "bool"):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            typ = {"int": int, "float": float, "str": str}.get(f.type, f.type) if isinstance(f.type, str) else f.type
            p.add_argument(flag, type=typ, default=f.default)
    return TrainConfig(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    train(parse_args())
