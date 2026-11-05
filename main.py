import modal
GPU = "T4"

app = modal.App("182_final_project")
image = modal.Image.debian_slim().uv_pip_install("torch", "torchvision", "numpy", "tqdm")


@app.function(image=image, gpu=GPU, timeout=60 * 30)
def train(epochs: int = 10, batch_size: int = 128, lr: float = 1e-3, hidden: int = 512):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    import tqdm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # CIFAR10 per-channel mean/std
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    train_ds = datasets.CIFAR10("/data", train=True, download=True, transform=transform)
    test_ds = datasets.CIFAR10("/data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 32 * 32, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 10),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss, correct, n = 0.0, 0, 0
        for x, y in tqdm.tqdm(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)

        test_acc = evaluate(model, test_loader, device)
        print(
            f"epoch {epoch + 1}/{epochs} | train loss {total_loss / n:.4f} "
            f"| train acc {correct / n:.4f} | test acc {test_acc:.4f}"
        )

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
def main(epochs: int = 10):
    acc = train.remote(epochs=epochs)
    print(f"Final test accuracy: {acc:.4f}")
