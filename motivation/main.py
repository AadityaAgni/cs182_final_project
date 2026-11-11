import modal
from models import MLP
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

@app.function(
    image=image,
    gpu=GPU,
    timeout=24 * 60 * 60,
    secrets=[modal.Secret.from_name("wandb-secret")],
    volumes={CKPT_DIR: volume, "/data": data_volume},
)
def train(L: int, group: str, epochs: int = 10, batch_size: int = 128, lr: float = 1e-3, hidden: int = 512):
    import os
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    import tqdm
    import wandb
    from monitor import log_jacobians

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    train_ds = datasets.CIFAR10("/data", train=True, download=True, transform=transforms.ToTensor())
    test_ds = datasets.CIFAR10("/data", train=False, download=True, transform=transforms.ToTensor())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

    config = dict(num_layers=L, epochs=epochs, batch_size=batch_size, lr=lr, hidden=hidden,
                  optimizer="SGD", dataset="CIFAR10",
                  jacobian_sample=0, jacobian_chunk_size=128, jacobian_every=1)
    model = MLP(num_layers=L,
                dataset='CIFAR10',
                width=hidden).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    with wandb.init(project="182_final_project", name=f"mlp_L{L}", group=group, config=config) as run:
        for epoch in range(epochs):
            model.train()
            total_loss, correct, n = 0.0, 0, 0
            for x, y in tqdm.tqdm(train_loader):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                logits = model(x)
                loss = loss_fn(logits, y)

                optimizer.zero_grad()
                measure = len(model.activations) > 1
                loss.backward(retain_graph=measure)
                step_log = {"train/loss_step": loss.item()}
                if measure:
                    path = f"{CKPT_DIR}/{run.id}/jacobians/step_{run.step:06d}.npz"
                    log_jacobians(model.activations, path)
                    step_log["jacobians/path"] = path
                model.activations.clear()
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                correct += (logits.argmax(1) == y).sum().item()
                n += x.size(0)
                run.log(step_log)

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
                artifact = wandb.Artifact(f"mlp_L{L}", type="model", metadata=config)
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
def main(num_layers: str = "1,2,4", epochs: int = 10):
    import uuid

    layers = [int(L) for L in num_layers.split(",")]
    group = uuid.uuid4().hex  # shared wandb group so all depths in this sweep show up together
    # .map runs one container per depth, all in parallel.
    results = train.map(layers, kwargs={"group": group, "epochs": epochs}, return_exceptions=True)
    for L, acc in zip(layers, results):
        if isinstance(acc, Exception):
            print(f"L={L}: FAILED -> {acc!r}")
        else:
            print(f"L={L}: final test accuracy {acc:.4f}")
