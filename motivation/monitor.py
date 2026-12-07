from pathlib import Path

import numpy as np
import torch


def get_jacobian(a_in: torch.Tensor, a_out: torch.Tensor, chunk_size: int = 128):
    """Return d a_out[0] / d a_in[0], shaped [out_features, in_features]."""
    assert a_in.requires_grad and a_out.requires_grad, "Activations must require grad"
    assert chunk_size > 0, "chunk_size must be positive"

    output = a_out[0].flatten()
    rows = []
    for start in range(0, output.numel(), chunk_size):
        count = min(chunk_size, output.numel() - start)
        basis = output.new_zeros(count, output.numel())
        basis[torch.arange(count), torch.arange(start, start + count)] = 1
        grad, = torch.autograd.grad(output, a_in, grad_outputs=basis,
                                   is_grads_batched=True, retain_graph=True)
        rows.append(grad[:, 0].flatten(1).detach().clone())
    return torch.cat(rows)


def get_interlayer_singular_values(activations):
    """One spectrum per layer pair, for the first example in the batch."""
    return {
        f"layer_{i}_to_{i + 1}": torch.linalg.svdvals(get_jacobian(a_in, a_out)).cpu().numpy()
        for i, (a_in, a_out) in enumerate(zip(activations[:-1], activations[1:]))
    }


def save_singular_values(singular_values, grad_norms, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        np.savez_compressed(file, **singular_values, **grad_norms)
    return path


def log_jacobians(activations, path):
    """Save the first example's singular values in a compressed ZIP archive."""
    grad = {}
    for i, activation in enumerate(activations):
        grad[f"grad_norms_{i}_{i+1}"] = np.array(activation.grad.norm().detach().cpu())
    
    return save_singular_values(get_interlayer_singular_values(activations), grad, path)


def make_input_path(x_a: torch.Tensor, x_b: torch.Tensor, num_points: int = 128) -> torch.Tensor:
    """Straight line from x_a to x_b in input space, [num_points, *x_a.shape]."""
    t = torch.linspace(0, 1, num_points, device=x_a.device).view(-1, *([1] * x_a.dim()))
    return (1 - t) * x_a + t * x_b


def shattered_gradient_stats(model, x_path: torch.Tensor, proj: torch.Tensor,
                             lags=(1, 2, 4, 8, 16, 32)) -> dict:
    """Shattered-gradients diagnostic (Balduzzi et al. 2017).

    Walks a 1-D path of inputs x(t) and takes the gradient of a fixed scalar f = proj · logits(x(t))
    w.r.t. the input and every hidden activation h^l. For each, returns the mean cosine between the
    gradient at t and at t + k ("shatter/<name>/lag<k>"). Smooth gradients keep cos near 1 out to
    large lags; shattered ones look like white noise, with cos ~ 0 even at lag 1.

    Gradients are the ones the model's backward actually produces (so the modified backward of the
    "backward" / "forward_rescaled" modes is included). Param .grad is left untouched.
    """
    with torch.enable_grad():
        x = x_path.detach().clone().requires_grad_(True)
        logits = model(x)
        acts = list(model.activations)
        model.activations = []
        grads = torch.autograd.grad((logits @ proj).sum(), [x, *acts])
    stats = {}
    for name, g in zip(["x", *(f"h{l}" for l in range(len(acts)))], grads):
        g = torch.nn.functional.normalize(g.detach().flatten(1).float(), dim=1)
        for k in lags:
            if k < len(g):
                stats[f"shatter/{name}/lag{k}"] = (g[:-k] * g[k:]).sum(1).mean().item()
    return stats


def fixed_shatter_probe(images: torch.Tensor, labels: torch.Tensor, num_classes: int,
                        num_points: int = 128, seed: int = 0):
    """Deterministic (path, proj): line between the first image and the first one of another class,
    and a fixed random unit direction over logits."""
    j = int((labels != labels[0]).nonzero()[0])
    gen = torch.Generator().manual_seed(seed)
    proj = torch.nn.functional.normalize(torch.randn(num_classes, generator=gen), dim=0)
    return make_input_path(images[0], images[j], num_points), proj.to(images.device)


def representation_rank_stats(model, x_probe: torch.Tensor, post_act=None) -> dict:
    """Rank-collapse diagnostic: how distinguishable different inputs stay with depth.

    Deep plain nets tend to map every input toward the same representation (rank collapse); residual
    connections are the standard fix. For a fixed probe batch, per layer l:
      rank/h{l}/erank  effective rank (Roy & Vetterli 2007) of the batch-centered representations
                       [B, width]: exp(entropy of normalized singular values); falls toward 1 as
                       inputs collapse onto one direction of variation.
      rank/h{l}/cos    mean pairwise cosine between (uncentered) representations of different inputs;
                       -> 1 means every input looks the same.
    rank/x/* gives the same numbers for the raw inputs as a reference.
    post_act maps the recorded activations to post-activations (ResidualMLP records pre-activations,
    so pass torch.relu there to compare like with like against MLP / OrthogonalizedMLP).
    """
    with torch.enable_grad():  # model.forward only records activations when they require grad
        model(x_probe)
        acts = [a.detach() for a in model.activations]
        model.activations = []
    if post_act is not None:
        acts = [post_act(a) for a in acts]
    stats = {}
    for name, h in zip(["x", *(f"h{l}" for l in range(len(acts)))], [x_probe.detach(), *acts]):
        h = h.flatten(1).float()
        s = torch.linalg.svdvals(h - h.mean(0))
        p = s / s.sum().clamp_min(1e-12)
        stats[f"rank/{name}/erank"] = torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item()
        u = torch.nn.functional.normalize(h, dim=1)
        B = len(u)
        stats[f"rank/{name}/cos"] = (((u @ u.T).sum() - B) / (B * (B - 1))).item()
    return stats
