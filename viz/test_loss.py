"""Final test loss (and test accuracy, as a check against the logged value) from each best-LR run's epoch_10.pt.

Checkpoints are expected in viz/data/checkpoints/ (<wandb_run>.pt for ours, residual_<run>.pt for residual).
Writes viz/data/test_loss.json.

    uv run python viz/test_loss.py --device cuda:1
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

VIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(VIZ.parent / "motivation"))
from models import MLP, OrthogonalizedMLP  # noqa: E402

import paper_plots as pp  # noqa: E402

CKPT = VIZ / "data" / "checkpoints"


class ResidualMLP(MLP):
    """config['residuals'] = [[i, i+1], ...]: h^(i+1) = relu(W h^(i) + b + h^(i)) (skip added before the ReLU)."""

    def __init__(self, num_layers, residuals):
        super().__init__(num_layers, "CIFAR10")
        self.res = {j for i, j in residuals}

    def forward(self, x):
        x = x.flatten(1)
        for j, layer in enumerate(self.hidden):
            x = self.act(layer(x) + x) if j in self.res else self.act(layer(x))
        return self.readout(x)


def load_test(device, root="/data/cifar10/cifar-10-batches-py"):
    with open(f"{root}/test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = torch.tensor(np.asarray(d[b"data"]), dtype=torch.float32, device=device) / 255.0
    return x, torch.tensor(d[b"labels"], device=device)


@torch.no_grad()
def evaluate(model, x, y):
    loss, correct = 0.0, 0
    for i in range(0, len(x), 1000):
        logits = model(x[i:i + 1000])
        loss += F.cross_entropy(logits, y[i:i + 1000], reduction="sum").item()
        correct += (logits.argmax(1) == y[i:i + 1000]).sum().item()
    return loss / len(x), correct / len(x)


def build(method, L, ckpt):
    cfg = ckpt["config"]
    if method == "residual":
        model = ResidualMLP(L, cfg["residuals"])
    elif method == "forward":
        model = OrthogonalizedMLP(L, "CIFAR10", ortho_layers=cfg["ortho_layers"], mode="forward")
    else:  # baseline, and backward (whose forward pass is the plain MLP)
        model = MLP(L, "CIFAR10")
    model.load_state_dict(ckpt["model"])
    return model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:1")
    a = p.parse_args()
    x, y = load_test(a.device)
    out = {}
    for m in pp.METHODS:
        for L in pp.DEPTHS:
            if not pp.has(m, L):
                continue
            path = CKPT / (f"residual_{pp.RESIDUAL_RUN[L]}.pt" if m == "residual"
                           else f"{pp.BEST[m][str(L)]['wandb_run']}.pt")
            ckpt = torch.load(path, map_location=a.device, weights_only=False)
            loss, acc = evaluate(build(m, L, ckpt).to(a.device), x, y)
            logged = pp.epoch_metrics(m, L)[-1]["test_acc"]
            out.setdefault(m, {})[str(L)] = dict(test_loss=loss, test_acc=acc, logged_test_acc=logged)
            print(f"{m:9s} L{L:<3d} test_loss {loss:.4f}  test_acc {acc:.4f}  (logged {logged:.4f})", flush=True)
    json.dump(out, open(VIZ / "data" / "test_loss.json", "w"), indent=1)
    print("wrote", VIZ / "data" / "test_loss.json")


if __name__ == "__main__":
    main()
