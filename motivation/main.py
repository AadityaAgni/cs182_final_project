import modal
from models import MLP, OrthogonalizedMLP, AlphaResidualMLP, ORTHO_MODES, ALPHA_MODES
GPU = ["L4", "A10G", "L40S"]  # cheapest first; Modal falls back down the list when one is scarce
CKPT_DIR = "/checkpoints"
CKPT_EVERY = 10
MODES = ("none", *ORTHO_MODES, *ALPHA_MODES)  # "none" = plain MLP baseline

app = modal.App("182_final_project")
image = (
    modal.Image.debian_slim()
    .uv_pip_install("torch", "torchvision", "numpy", "tqdm", "wandb")
    .add_local_python_source("models", "monitor")
)
volume = modal.Volume.from_name("182-checkpoints", create_if_missing=True)
data_volume = modal.Volume.from_name("cs182-cifar10", create_if_missing=True)

@app.function(
    image=image,
    gpu=GPU,
    timeout=24 * 60 * 60,
    secrets=[modal.Secret.from_name("wandb-secret")],
    volumes={CKPT_DIR: volume, "/data": data_volume},
)
def train(L: int, mode: str, group: str, epochs: int = 10, batch_size: int = 128, lr: float = 1e-3,
          hidden: int = 512, jacobian_every: int = 50, shatter_every: int = 50, c: float = 1.0):
    import os
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    import tqdm
    import wandb
    from monitor import (log_jacobians, shattered_gradient_stats, fixed_shatter_probe,
                         representation_rank_stats)

    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose from {MODES}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    train_ds = datasets.CIFAR10("/data", train=True, download=True, transform=transforms.ToTensor())
    test_ds = datasets.CIFAR10("/data", train=False, download=True, transform=transforms.ToTensor())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

    # Orthogonalize every hidden->hidden Jacobian; skip the input projection (hidden[0]) and the
    # readout, matching where a residual baseline would (not) have skip connections.
    is_alpha = mode in ALPHA_MODES
    ortho_layers = list(range(1, L)) if mode != "none" else []  # alpha modes: the residual layers
    name = (f"mlp_L{L}_{mode}" + (f"_c{c:g}" if is_alpha else "")
            + (f"_lr{lr:g}" if lr != 1e-3 else ""))
    config = dict(num_layers=L, mode=mode, ortho_layers=ortho_layers, epochs=epochs, c=c if is_alpha else None,
                  batch_size=batch_size, lr=lr, hidden=hidden, optimizer="SGD", dataset="CIFAR10",
                  jacobian_sample=0, jacobian_chunk_size=128, jacobian_every=jacobian_every,
                  shatter_every=shatter_every, shatter_points=128)
    if mode == "none":
        model = MLP(num_layers=L, dataset="CIFAR10", width=hidden)
    elif is_alpha:
        model = AlphaResidualMLP(num_layers=L, dataset="CIFAR10", realization=mode.removeprefix("alpha_"),
                                 c=c, width=hidden)
    else:
        model = OrthogonalizedMLP(num_layers=L, dataset="CIFAR10", ortho_layers=ortho_layers,
                                  mode=mode, width=hidden)
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    probe_x = torch.stack([test_ds[i][0] for i in range(256)]).to(device)  # fixed probe batch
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
                for h in model.activations:
                    h.retain_grad()  # so we can log ||dL/dh^l|| after backward
                measure = len(model.activations) > 1 and step % jacobian_every == 0
                loss.backward(retain_graph=measure)
                step_log = {"train/loss_step": loss.item()}
                grad_norms = torch.stack([h.grad.norm() for h in model.activations]).tolist()
                step_log.update({f"grad_norm/h{l}": g for l, g in enumerate(grad_norms)})
                if is_alpha:  # every alpha mode (constant for the analytical ones), per residual layer
                    step_log.update({f"alpha/l{l + 1}": a for l, a in enumerate(model.alphas.tolist())})
                if measure:
                    path = f"{CKPT_DIR}/{run.id}/jacobians/step_{step:06d}.npz"
                    log_jacobians(model.activations, path)
                    step_log["jacobians/path"] = path
                model.activations.clear()
                if step % shatter_every == 0:  # before the update, so step 0 = init
                    step_log.update(shattered_gradient_stats(model, shatter_path, shatter_proj))
                    step_log.update(representation_rank_stats(model, probe_x))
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
                f"[{name}] epoch {epoch + 1}/{epochs} | train loss {total_loss / n:.4f} "
                f"| train acc {correct / n:.4f} | test acc {test_acc:.4f}"
            )

            if (epoch + 1) % CKPT_EVERY == 0 or epoch + 1 == epochs:
                path = f"{CKPT_DIR}/{run.id}/epoch_{epoch + 1}.pt"
                os.makedirs(os.path.dirname(path), exist_ok=True)
                torch.save({"epoch": epoch + 1, "num_layers": L, "mode": mode, "config": config,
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
def main(num_layers: str = "2,4,8,16,32,64", modes: str = "none,forward,backward", epochs: int = 10,
         jacobian_every: int = 50, lrs: str = "1e-3", shatter_every: int = 50,
         cs: str = "0.01,0.05,0.1,0.2", c_learned: float = 1.0):
    """cs: c values swept for the fixed-alpha modes (alpha_analytical, alpha_analytical_weak).
    c_learned: single c for the learned modes (alpha initialized to c_learned / L), one run per lr."""
    import uuid

    layers = [int(L) for L in num_layers.split(",")]
    mode_list = [m.strip() for m in modes.split(",")]
    bad = [m for m in mode_list if m not in MODES]
    if bad:
        raise ValueError(f"Unknown modes {bad}; choose from {MODES}")
    lr_list = [float(lr) for lr in lrs.split(",")]
    c_list = [float(c) for c in cs.split(",")]

    def c_values(mode):
        if mode in ("alpha_analytical", "alpha_analytical_weak"):
            return c_list
        if mode in ALPHA_MODES:
            return [c_learned]
        return [None]  # non-alpha modes ignore c

    runs = [(L, m, lr, c) for m in mode_list for L in layers for lr in lr_list for c in c_values(m)]
    group = uuid.uuid4().hex  # shared wandb group so the whole sweep shows up together
    print(f"Launching {len(runs)} runs in wandb group {group}")
    # One container per (depth, mode, lr, c), all in parallel.
    handles = [train.spawn(L, m, group, epochs=epochs, lr=lr, jacobian_every=jacobian_every,
                           shatter_every=shatter_every, c=1.0 if c is None else c)
               for L, m, lr, c in runs]
    for (L, m, lr, c), h in zip(runs, handles):
        label = f"L={L} mode={m} lr={lr:g}" + (f" c={c:g}" if c is not None else "")
        try:
            print(f"{label}: final test accuracy {h.get():.4f}")
        except Exception as e:
            print(f"{label}: FAILED -> {e!r}")
