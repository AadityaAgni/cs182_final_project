from pathlib import Path

import numpy as np
import torch


def get_jacobian(a_in: torch.Tensor, a_out: torch.Tensor):
    """Return d a_out[b] / d a_in[b] for every b, shaped [B, out_features, in_features]."""
    assert a_in.requires_grad and a_out.requires_grad, "Activations must require grad"

    jacobians = []
    for b in range(a_out.shape[0]):
        rows = []
        for value in a_out[b].flatten():
            grad, = torch.autograd.grad(value, a_in, retain_graph=True)
            rows.append(grad[b].flatten().detach().clone())
        jacobians.append(torch.stack(rows))
    return torch.stack(jacobians)


def get_interlayer_singular_values(activations):
    """One [B, min(out_features, in_features)] spectrum array per layer pair."""
    return {
        f"layer_{i}_to_{i + 1}": torch.linalg.svdvals(get_jacobian(a_in, a_out)).cpu().numpy()
        for i, (a_in, a_out) in enumerate(zip(activations[:-1], activations[1:]))
    }


def save_singular_values(singular_values, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        np.savez_compressed(file, **singular_values)
    return path


def log_jacobians(activations, path):
    """Save all examples' singular values, not matrices, in a compressed ZIP archive."""
    return save_singular_values(get_interlayer_singular_values(activations), path)
