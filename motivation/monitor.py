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
