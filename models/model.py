"""Base CIFAR-10 MLP and the training-time diagnostics shared by every method.

    h^(0) = relu(W_0 x + b_0)                   input projection, the same for every method
    h^(i) = block(i, W_i, h^(i-1))              i = 1 .. L-1, defined by each method (plain ReLU layer here)
    logits = W_out h^(L-1) + b_out

Each block calls `self.record(t)` on the hidden output h^(i) whose gradient and Jacobians are logged.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IN_DIM, NUM_CLASSES = 3 * 32 * 32, 10  # CIFAR-10, flattened


class MLP(nn.Module):
    """Plain ReLU MLP (the baseline): h^(i) = relu(W_i h^(i-1) + b_i)."""

    post_act = None  # optional mapping from recorded tensors to representations for rank_stats

    def __init__(self, num_layers: int, width: int = 512):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.num_layers = num_layers
        self.width = width
        dims = [IN_DIM] + [width] * num_layers
        self.hidden = nn.ModuleList(nn.Linear(d_in, d_out) for d_in, d_out in zip(dims[:-1], dims[1:]))
        self.readout = nn.Linear(width, NUM_CLASSES)
        for layer in [*self.hidden, self.readout]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        self.activations: list[torch.Tensor] = []

    def block(self, i: int, layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(layer(x))
        self.record(h)
        return h

    def record(self, t: torch.Tensor):
        if t.requires_grad:
            self.activations.append(t)

    def step_stats(self) -> dict:
        """Extra per-step wandb metrics (the alpha methods' α); none for most methods."""
        return {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        self.activations = []
        for i, layer in enumerate(self.hidden):
            x = self.block(i, layer, x)
        return self.readout(x)

    # ------------------------------------------------------------------------- diagnostics

    def jacobian_singular_values(self, matrix: torch.Tensor) -> torch.Tensor:
        return torch.linalg.svdvals(matrix)

    def save_jacobians(self, path) -> Path:
        """Write the singular values of every inter-layer Jacobian (first example of the batch) and the batch
        gradient norm at every recorded activation to `path` (.npz). Call after loss.backward(retain_graph=True)
        with retain_grad() on self.activations:
            layer_{i}_to_{i+1}     [width] singular values of d act^(i+1) / d act^(i)
            grad_norms_{i}_{i+1}   ‖∂loss/∂act^(i)‖ over the batch
        """
        acts = self.activations
        # gradient norms first: the batched autograd.grad calls below overwrite the retained .grad
        grad_norms = {f"grad_norms_{i}_{i + 1}": np.array(a.grad.norm().detach().cpu()) for i, a in enumerate(acts)}
        arrays = {f"layer_{i}_to_{i + 1}": self.jacobian_singular_values(jacobian(a_in, a_out)).cpu().numpy()
                  for i, (a_in, a_out) in enumerate(zip(acts[:-1], acts[1:]))}
        arrays.update(grad_norms)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            np.savez_compressed(f, **arrays)
        return path

    def shatter_stats(self, x_path: torch.Tensor, proj: torch.Tensor, lags=(1, 2, 4, 8, 16, 32)) -> dict:
        """Shattered-gradients diagnostic (Balduzzi et al. 2017).

        Walks a 1-D path of inputs x(t) and takes the gradient of a fixed scalar f = proj · logits(x(t)) w.r.t. the
        input and every recorded activation. For each, returns the mean cosine between the gradient at t and at
        t + k ("shatter/<name>/lag<k>"). Smooth gradients keep cos near 1 out to large lags; shattered ones look
        like white noise, with cos ~ 0 even at lag 1. The gradients are the ones the model's backward actually
        produces (so the modified backward of backward / forward_rescaled is included); param .grad is untouched.
        """
        with torch.enable_grad():
            x = x_path.detach().clone().requires_grad_(True)
            logits = self(x)
            acts, self.activations = list(self.activations), []
            grads = torch.autograd.grad((logits @ proj).sum(), [x, *acts])
        stats = {}
        for name, g in zip(["x", *(f"h{l}" for l in range(len(acts)))], grads):
            g = F.normalize(g.detach().flatten(1).float(), dim=1)
            for k in lags:
                if k < len(g):
                    stats[f"shatter/{name}/lag{k}"] = (g[:-k] * g[k:]).sum(1).mean().item()
        return stats

    def rank_stats(self, x_probe: torch.Tensor) -> dict:
        """Rank-collapse diagnostic: how distinguishable different inputs stay with depth. Per layer l, for a fixed
        probe batch:
          rank/h{l}/erank  effective rank (Roy & Vetterli 2007) of the batch-centered representations [B, width]:
                           exp(entropy of normalized singular values); falls toward 1 as inputs collapse
          rank/h{l}/cos    mean pairwise cosine between (uncentered) representations of different inputs
        rank/x/* gives the same numbers for the raw inputs. Uses post-activations for every method.
        """
        with torch.enable_grad():  # activations are only recorded when they require grad
            self(x_probe)
            acts, self.activations = [a.detach() for a in self.activations], []
        if self.post_act is not None:
            acts = [self.post_act(a) for a in acts]
        stats = {}
        for name, h in zip(["x", *(f"h{l}" for l in range(len(acts)))], [x_probe.detach(), *acts]):
            h = h.flatten(1).float()
            s = torch.linalg.svdvals(h - h.mean(0))
            p = s / s.sum().clamp_min(1e-12)
            stats[f"rank/{name}/erank"] = torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item()
            u = F.normalize(h, dim=1)
            stats[f"rank/{name}/cos"] = (((u @ u.T).sum() - len(u)) / (len(u) * (len(u) - 1))).item()
        return stats


def jacobian(a_in: torch.Tensor, a_out: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
    """d a_out[0] / d a_in[0], shaped [out_features, in_features], through the model's actual backward."""
    output = a_out[0].flatten()
    rows = []
    for start in range(0, output.numel(), chunk_size):
        count = min(chunk_size, output.numel() - start)
        basis = output.new_zeros(count, output.numel())
        basis[torch.arange(count), torch.arange(start, start + count)] = 1
        grad, = torch.autograd.grad(output, a_in, grad_outputs=basis, is_grads_batched=True, retain_graph=True)
        rows.append(grad[:, 0].flatten(1).detach().clone())
    return torch.cat(rows)


def shatter_probe(images: torch.Tensor, labels: torch.Tensor, num_points: int = 128, seed: int = 0):
    """Fixed (path, proj) for shatter_stats: the straight line from the first image to the first image of another
    class, and a fixed random unit direction over the logits."""
    j = int((labels != labels[0]).nonzero()[0])
    proj = F.normalize(torch.randn(NUM_CLASSES, generator=torch.Generator().manual_seed(seed)), dim=0)
    t = torch.linspace(0, 1, num_points, device=images.device).view(-1, *([1] * images[0].dim()))
    return (1 - t) * images[0] + t * images[j], proj.to(images.device)
