from hashlib import sha256
import json
from pathlib import Path

import modal
from models import ResidualMLP, normalize_residuals
GPU = "T4"
CKPT_DIR = "/checkpoints"
CKPT_EVERY = 5

app = modal.App("182_final_project")
image = (
    modal.Image.debian_slim()
    .uv_pip_install("torch", "torchvision", "numpy", "tqdm", "wandb")
    .add_local_python_source("models", "monitor")
)
volume = modal.Volume.from_name("182-checkpoints", create_if_missing=True)
data_volume = modal.Volume.from_name("cs182-cifar10")


def load_specs(num_layers: str, config: str):
    if config and num_layers:
        raise ValueError("Use either --config or --num-layers")
    if config:
        with Path(config).open(encoding="utf-8") as file:
            specs = json.load(file)
    else:
        specs = [{"L": int(depth), "residuals": []} for depth in (num_layers or "1,2,4").split(",")]

    if not isinstance(specs, list) or not specs:
        raise ValueError("The sweep config must be a non-empty JSON array")
    for index, spec in enumerate(specs, start=1):
        if not isinstance(spec, dict) or spec.keys() != {"L", "residuals"}:
            raise ValueError(f"Spec {index} must contain exactly L and residuals")
        try:
            edges = normalize_residuals(spec["L"], spec["residuals"])
        except ValueError as error:
            raise ValueError(f"Spec {index}: {error}") from error
        spec["residuals"] = [list(edge) for edge in edges]
    return specs


def architecture_name(L: int, residuals: list[list[int]], scale_residual_init: bool = False,
                      lr: float = 1e-3, seed: int = 0) -> str:
    name = f"mlp_L{L}"
    if residuals:
        digest = sha256(json.dumps(residuals, separators=(",", ":")).encode()).hexdigest()[:12]
        name = f"{name}_residual_{digest}"
        if scale_residual_init:
            name = f"{name}_scaled"
    return f"{name}_lr{lr:g}_s{seed}"


@app.function(
    image=image,
    gpu=GPU,
    timeout=24 * 60 * 60,
    secrets=[modal.Secret.from_name("wandb-secret")],
    volumes={CKPT_DIR: volume, "/data": data_volume},
)
def train(spec: dict, group: str, epochs: int = 20, batch_size: int = 128, lr: float = 1e-3,
          hidden: int = 512, seed: int = 0, scale_residual_init: bool = True, shatter_every: int = 50,
          jacobian_every: int = 50):
    import os
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    import tqdm
    import wandb
    from monitor import (log_jacobians, shattered_gradient_stats, fixed_shatter_probe,
                         representation_rank_stats)

    L, residuals = spec["L"], spec["residuals"]
    name = architecture_name(L, residuals, scale_residual_init, lr, seed)
    torch.manual_seed(seed)
    train_generator = torch.Generator().manual_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    train_ds = datasets.CIFAR10("/data", train=True, download=True, transform=transforms.ToTensor())
    test_ds = datasets.CIFAR10("/data", train=False, download=True, transform=transforms.ToTensor())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4,
                              pin_memory=True, generator=train_generator)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

    config = dict(num_layers=L, residuals=residuals, scale_residual_init=scale_residual_init,
                  epochs=epochs, batch_size=batch_size, lr=lr, hidden=hidden, optimizer="SGD", dataset="CIFAR10", seed=seed,
                  jacobian_sample=0, jacobian_chunk_size=128, jacobian_every=jacobian_every,
                  shatter_every=shatter_every, shatter_points=128)
    model = ResidualMLP(num_layers=L,
                dataset='CIFAR10',
                width=hidden,
                residuals=residuals,
                scale_residual_init=scale_residual_init).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    # Same probes as main.py, so shatter/* and rank/* are directly comparable across the two scripts.
    probe_x = torch.stack([test_ds[i][0] for i in range(256)]).to(device)
    probe_y = torch.tensor([test_ds[i][1] for i in range(256)], device=device)
    shatter_path, shatter_proj = fixed_shatter_probe(probe_x, probe_y, num_classes=10, num_points=128)
    step = 0

    config.update(gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu")
    with wandb.init(project="182_final_project", name=name, group=group, config=config) as run:
        # every hyperparameter of this run, next to its checkpoints: <CKPT_DIR>/<run id>/config.json
        os.makedirs(f"{CKPT_DIR}/{run.id}", exist_ok=True)
        with open(f"{CKPT_DIR}/{run.id}/config.json", "w") as f:
            json.dump(dict(config, name=name, group=group, run_id=run.id), f, indent=2)
        volume.commit()
        for epoch in range(epochs):
            model.train()
            total_loss, correct, n = 0.0, 0, 0
            for x, y in tqdm.tqdm(train_loader):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                logits = model(x)
                loss = loss_fn(logits, y)
                if not torch.isfinite(loss) and not run.summary.get("diverged"):  # note it, keep training
                    run.summary["diverged"] = True
                    run.summary["diverged_step"] = step
                    print(f"[{name}] loss is not finite at step {step}")

                optimizer.zero_grad()
                for activation in model.activations:
                    activation.retain_grad()  # so we can log ||dL/da^l|| after backward
                measure = len(model.activations) > 1 and step % jacobian_every == 0
                loss.backward(retain_graph=measure)
                step_log = {"train/loss_step": loss.item()}
                # Same keys as main.py; ResidualMLP records pre-activations, so this is ||dL/da^l||.
                grad_norms = torch.stack([a.grad.norm() for a in model.activations]).tolist()
                step_log.update({f"grad_norm/h{l}": g for l, g in enumerate(grad_norms)})
                if measure:
                    path = f"{CKPT_DIR}/{run.id}/jacobians/step_{run.step:06d}.npz"
                    log_jacobians(model.activations, path)
                    step_log["jacobians/path"] = path
                model.activations.clear()
                if step % shatter_every == 0:  # before the update, so step 0 = init
                    # NB: ResidualMLP records pre-activations, so shatter/h{l} here is dL/da^l (vs dL/dh^l
                    # in main.py); shatter/x/* is the like-for-like comparison. rank/* uses relu(a) = h.
                    step_log.update(shattered_gradient_stats(model, shatter_path, shatter_proj))
                    step_log.update(representation_rank_stats(model, probe_x, post_act=torch.relu))
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                correct += (logits.argmax(1) == y).sum().item()
                n += x.size(0)
                run.log(step_log)
                step += 1

            test_loss, test_acc = evaluate(model, test_loader, device)
            run.log({"epoch": epoch + 1, "train/loss": total_loss / n, "train/acc": correct / n,
                     "test/loss": test_loss, "test/acc": test_acc})
            print(
                f"[{name}] epoch {epoch + 1}/{epochs} | train loss {total_loss / n:.4f} "
                f"| train acc {correct / n:.4f} | test loss {test_loss:.4f} | test acc {test_acc:.4f}"
            )

            if (epoch + 1) % CKPT_EVERY == 0 or epoch + 1 == epochs:
                path = f"{CKPT_DIR}/{run.id}/epoch_{epoch + 1}.pt"
                os.makedirs(os.path.dirname(path), exist_ok=True)
                torch.save({"epoch": epoch + 1, "num_layers": L, "config": config,
                            "model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
                volume.commit()
                artifact = wandb.Artifact(name, type="model", metadata=config)
                artifact.add_file(path)
                run.log_artifact(artifact, aliases=[f"epoch_{epoch + 1}"])

    return test_acc


def evaluate(model, loader, device):
    """(mean cross-entropy loss, accuracy) on `loader`."""
    import torch
    import torch.nn.functional as F

    model.eval()
    loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss += F.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
    return loss / n, correct / n


@app.local_entrypoint()
def main(num_layers: str = "", epochs: int = 20, config: str = "", depths: str = "", seeds: str = "0", lrs: str = "1e-3",
         group: str = "", gpu: str = "", background: bool = False,
         scale_residual_init: bool = True, shatter_every: int = 50, jacobian_every: int = 50):
    """Every (spec, lr, seed) combination runs in its own container, all in parallel.

    --depths 4,8        only run the specs in --config with these depths
    --lrs 1e-3,3e-3     sweep these learning rates for every spec
    --seeds 0,1,2       repeat every run with each seed
    --group NAME        wandb group (default: random)
    --gpu L4            override the default GPU (T4)
    """
    import uuid

    specs = load_specs(num_layers, config)
    if depths:
        specs = [spec for spec in specs if str(spec["L"]) in depths.split(",")]
    configs = [(spec, float(lr)) for spec in specs for lr in lrs.split(",")]
    runs = [(spec, lr, int(s)) for spec, lr in configs for s in seeds.split(",")]
    group = group or uuid.uuid4().hex
    fn = train.with_options(gpu=gpu) if gpu else train
    calls = [fn.spawn(spec, group=group, epochs=epochs, lr=lr, seed=s, scale_residual_init=scale_residual_init,
                      shatter_every=shatter_every, jacobian_every=jacobian_every) for spec, lr, s in runs]
    print(f"Submitted {len(calls)} training jobs to W&B group {group}.")
    for (spec, lr, s), call in zip(runs, calls):
        label = f"L={spec['L']} lr={lr:g} seed={s}"
        if background:
            print(f"{label}: function call {call.object_id}")
            continue
        try:
            print(f"{label}: final test accuracy {call.get():.4f}")
        except Exception as e:
            print(f"{label}: FAILED -> {e!r}")
