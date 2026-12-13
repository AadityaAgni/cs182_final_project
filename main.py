"""Train the CIFAR-10 MLPs on Modal: one container per (method, depth, lr, seed), all in parallel.

    modal run --detach main.py --methods baseline,forward --num-layers 4,8 --lrs 1e-2 --seeds 0,1,2 --group final

Methods: baseline, forward, forward_rescaled, backward, residual, alpha_analytical, alpha_analytical_weak,
alpha_learned, alpha_learned_sigmoid (see models/).
Every run logs to wandb (project 182_final_project, the given group) and writes to the 182-checkpoints volume
under <run id>/:
    config.json                every hyperparameter of the run (also the wandb config)
    jacobians/step_XXXXXX.npz  every `jacobian_every` steps: singular values of each inter-layer Jacobian
                               (first example of the batch) and the batch gradient norm at each layer
    epoch_X.pt                 every CKPT_EVERY epochs and at the end: weights + optimizer state + config
                               (also logged as a wandb model artifact)
wandb per step: train/loss_step, grad_norm/h{l}; every `shatter_every` steps: shatter/*, rank/*;
per epoch: train/loss, train/acc, test/loss, test/acc.
"""
import modal

from models import METHODS

GPU = "T4"  # override per launch with --gpu
CKPT_DIR = "/checkpoints"
CKPT_EVERY = 5  # epochs

app = modal.App("182_final_project")
image = (
    modal.Image.debian_slim(python_version="3.13")  # pinned: Modal no longer builds the local 3.10
    .uv_pip_install("torch", "torchvision", "numpy", "tqdm", "wandb")
    .add_local_python_source("models")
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
def train(L: int, method: str, group: str, epochs: int = 20, batch_size: int = 128, lr: float = 1e-3,
          hidden: int = 512, jacobian_every: int = 50, shatter_every: int = 50, seed: int = 0, c: float = 1.0):
    import json
    import os

    import torch
    import torch.nn as nn
    import tqdm
    import wandb
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    import models.backward
    from models.model import shatter_probe
    from models.residual import Residual

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        models.backward.NS_DTYPE = torch.float16  # pre-Ampere (T4): bf16 is emulated and slow; fp16 is fast here
    torch.manual_seed(seed)
    train_ds = datasets.CIFAR10("/data", train=True, download=True, transform=transforms.ToTensor())
    test_ds = datasets.CIFAR10("/data", train=False, download=True, transform=transforms.ToTensor())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True,
                              generator=torch.Generator().manual_seed(seed))
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

    is_alpha = method.startswith("alpha_")
    name = f"mlp_L{L}_{method}" + (f"_c{c:g}" if is_alpha else "") + f"_lr{lr:g}_s{seed}"
    config = dict(num_layers=L, method=method, epochs=epochs, batch_size=batch_size, lr=lr, hidden=hidden,
                  optimizer="SGD", dataset="CIFAR10", seed=seed, jacobian_sample=0, jacobian_chunk_size=128,
                  jacobian_every=jacobian_every, shatter_every=shatter_every, shatter_points=128)
    if method in ("forward", "forward_rescaled", "backward") or is_alpha:
        config.update(ortho_layers=list(range(1, L)))  # every hidden->hidden layer; not the input projection
    if method == "backward":
        config.update(ns_dtype=str(models.backward.NS_DTYPE))
    if method == "residual":
        config.update(residuals=Residual.residual_edges(L), scale_residual_init=True,
                      residual_addition="post_relu", activation_recording="block_output")
    if is_alpha:
        config.update(c=c)
    model = METHODS[method](L, hidden, **({"c": c} if is_alpha else {})).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    probe_x = torch.stack([test_ds[i][0] for i in range(256)]).to(device)  # fixed probe batch
    probe_y = torch.tensor([test_ds[i][1] for i in range(256)], device=device)
    shatter_path, shatter_proj = shatter_probe(probe_x, probe_y, num_points=128)

    step = 0
    config.update(gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu")
    with wandb.init(project="182_final_project", name=name, group=group, config=config) as run:
        run_dir = f"{CKPT_DIR}/{run.id}"
        os.makedirs(run_dir, exist_ok=True)
        with open(f"{run_dir}/config.json", "w") as f:
            json.dump(dict(config, name=name, group=group, run_id=run.id), f, indent=2)
        volume.commit()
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
                step_log.update(model.step_stats())  # alpha methods: α per residual layer
                if measure:
                    path = f"{run_dir}/jacobians/step_{step:06d}.npz"
                    model.save_jacobians(path)
                    step_log["jacobians/path"] = path
                model.activations.clear()
                if step % shatter_every == 0:  # before the update, so step 0 = init
                    step_log.update(model.shatter_stats(shatter_path, shatter_proj))
                    step_log.update(model.rank_stats(probe_x))
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                correct += (logits.argmax(1) == y).sum().item()
                n += x.size(0)
                run.log(step_log)
                step += 1

            test_loss, test_acc = evaluate(model, test_loader, device)
            run.log({"epoch": epoch + 1, "train/loss": total_loss / n, "train/acc": correct / n,
                     "test/loss": test_loss, "test/acc": test_acc})
            print(f"[{name}] epoch {epoch + 1}/{epochs} | train loss {total_loss / n:.4f} "
                  f"| train acc {correct / n:.4f} | test loss {test_loss:.4f} | test acc {test_acc:.4f}")

            if (epoch + 1) % CKPT_EVERY == 0 or epoch + 1 == epochs:
                path = f"{run_dir}/epoch_{epoch + 1}.pt"
                torch.save({"epoch": epoch + 1, "num_layers": L, "method": method, "config": config,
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
def main(methods: str = "baseline,forward,backward", num_layers: str = "4,8,16,32,64", lrs: str = "1e-3",
         seeds: str = "0", epochs: int = 20, group: str = "", gpu: str = "", jacobian_every: int = 50,
         shatter_every: int = 50, cs: str = "0.01,0.05,0.1,0.2", c_learned: float = 1.0):
    """Every (method, depth, lr, seed) combination runs in its own container, all in parallel.

    --methods baseline,forward      any of baseline, forward, forward_rescaled, backward, residual,
                                    alpha_analytical, alpha_analytical_weak, alpha_learned, alpha_learned_sigmoid
    --num-layers 4,8                depths
    --lrs 1e-3,3e-3                 learning rates (every one is run at every method and depth)
    --seeds 0,1,2                   repeat every run with each seed
    --group NAME                    wandb group (default: random)
    --gpu L4                        override the default GPU (T4)
    --cs 0.01,0.05,0.1,0.2          c values swept for alpha_analytical (α = c/L) and alpha_analytical_weak (α = c)
    --c-learned 1.0                 c for alpha_learned / alpha_learned_sigmoid (α initialized to c/L)
    """
    import uuid

    method_list = [m.strip() for m in methods.split(",")]
    bad = [m for m in method_list if m not in METHODS]
    if bad:
        raise ValueError(f"Unknown methods {bad}; choose from {list(METHODS)}")
    def c_values(m):
        if m in ("alpha_analytical", "alpha_analytical_weak"):
            return [float(c) for c in cs.split(",")]
        return [c_learned] if m.startswith("alpha_") else [1.0]  # non-alpha methods ignore c

    runs = [(int(L), m, float(lr), int(s), c) for m in method_list for L in num_layers.split(",")
            for lr in lrs.split(",") for s in seeds.split(",") for c in c_values(m)]
    group = group or uuid.uuid4().hex  # shared wandb group so the whole sweep shows up together
    print(f"Launching {len(runs)} runs in wandb group {group}")
    fn = train.with_options(gpu=gpu) if gpu else train
    handles = [fn.spawn(L, m, group, epochs=epochs, lr=lr, jacobian_every=jacobian_every,
                        shatter_every=shatter_every, seed=s, c=c) for L, m, lr, s, c in runs]
    for (L, m, lr, s, c), h in zip(runs, handles):
        label = f"L={L} method={m} lr={lr:g} seed={s}" + (f" c={c:g}" if m.startswith("alpha_") else "")
        try:
            print(f"{label}: final test accuracy {h.get():.4f}")
        except Exception as e:
            print(f"{label}: FAILED -> {e!r}")
