from hashlib import sha256
import json
from pathlib import Path

import modal
from models import ResidualMLP, normalize_residuals
GPU = "T4"
CKPT_DIR = "/checkpoints"
CKPT_EVERY = 10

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


def architecture_name(L: int, residuals: list[list[int]], scale_residual_init: bool = False) -> str:
    name = f"mlp_L{L}"
    if residuals:
        digest = sha256(json.dumps(residuals, separators=(",", ":")).encode()).hexdigest()[:12]
        name = f"{name}_residual_{digest}"
        if scale_residual_init:
            name = f"{name}_scaled"
    return name


@app.function(
    image=image,
    gpu=GPU,
    timeout=24 * 60 * 60,
    secrets=[modal.Secret.from_name("wandb-secret")],
    volumes={CKPT_DIR: volume, "/data": data_volume},
)
def train(spec: dict, group: str, epochs: int = 10, batch_size: int = 128, lr: float = 1e-3,
          hidden: int = 512, seed: int = 0, scale_residual_init: bool = True, shatter_every: int = 50):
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
    name = architecture_name(L, residuals, scale_residual_init)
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
                  jacobian_sample=0, jacobian_chunk_size=128, jacobian_every=1,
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

    with wandb.init(project="182_final_project", name=name, group=group, config=config) as run:
        for epoch in range(epochs):
            model.train()
            total_loss, correct, n = 0.0, 0, 0
            for x, y in tqdm.tqdm(train_loader):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                logits = model(x)
                loss = loss_fn(logits, y)

                optimizer.zero_grad()
                measure = len(model.activations) > 1
                if measure:
                    for activation in model.activations:
                        activation.retain_grad()
                loss.backward(retain_graph=measure)
                step_log = {"train/loss_step": loss.item()}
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

            test_acc = evaluate(model, test_loader, device)
            run.log({"epoch": epoch + 1, "train/loss": total_loss / n,
                     "train/acc": correct / n, "test/acc": test_acc})
            print(
                f"epoch {epoch + 1}/{epochs} | train loss {total_loss / n:.4f} "
                f"| train acc {correct / n:.4f} | test acc {test_acc:.4f}"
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
    import torch

    model.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            n += x.size(0)
    return correct / n


@app.local_entrypoint()
def main(num_layers: str = "", epochs: int = 10, config: str = "", seed: int = 0,
         background: bool = False, scale_residual_init: bool = True, shatter_every: int = 50):
    import uuid

    specs = load_specs(num_layers, config)
    group = uuid.uuid4().hex
    if background:
        calls = [
            train.spawn(spec, group=group, epochs=epochs, seed=seed,
                        scale_residual_init=scale_residual_init, shatter_every=shatter_every)
            for spec in specs
        ]
        print(f"Submitted {len(calls)} durable training jobs to W&B group {group}.")
        for spec, call in zip(specs, calls):
            label = f"L={spec['L']}, residuals={spec['residuals']}"
            print(f"{label}: function call {call.object_id}")
        return

    # Each architecture is trained in a separate Modal invocation.
    results = train.map(
        specs,
        kwargs={"group": group, "epochs": epochs, "seed": seed,
                "scale_residual_init": scale_residual_init, "shatter_every": shatter_every},
        return_exceptions=True,
    )
    for spec, acc in zip(specs, results):
        label = f"L={spec['L']}, residuals={spec['residuals']}"
        if isinstance(acc, Exception):
            print(f"{label}: FAILED -> {acc!r}")
        else:
            print(f"{label}: final test accuracy {acc:.4f}")
