"""Local Jacobian spectra and hidden-state gradient norms across BPTT timesteps.

Spectra use sample 0 of the effective batch, matching motivation/monitor.py.
Gradient norms cover the entire effective batch, including all microbatches.
For h_t = tanh(W_ih x_t + W_hh h_{t-1} + b), the local Jacobians are
 diag(1 - h_t**2) W_ih and diag(1 - h_t**2) W_hh.
These formulas include the tanh derivative and use the actual forward weights.
"""
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def record(model, weights, measurements: dict, include_spectra: bool):
    """Call after each microbatch backward, before releasing activations."""
    for layer, states in enumerate(model.activations):
        key = f"layer_{layer}_grad_norm_squared"
        norms = torch.stack([h.grad.square().sum() for h in states]).cpu().numpy()
        measurements[key] = measurements.get(key, 0) + norms
        if include_spectra:
            # Loop over time to avoid allocating [T, H, H] Jacobians on the GPU.
            for kind, name in (("input", "ih"), ("recurrent", "hh")):
                weight = weights[f"layers.{layer}.{name}"].detach()
                spectra = [torch.linalg.svdvals((1 - h[0].detach().square())[:, None] * weight).cpu().numpy()
                           for h in states]
                measurements[f"layer_{layer}_{kind}_singular_values"] = np.stack(spectra)
    if include_spectra:
        measurements["head_singular_values"] = torch.linalg.svdvals(weights["head"].detach()).cpu().numpy()
        measurements["timesteps"] = np.arange(1, len(model.activations[0]) + 1)
        measurements["sample_index"] = np.array(0)


def save(measurements: dict, path: str | Path) -> Path:
    """Store spectra [time, rank] and gradient norms [time] in a compressed NPZ."""
    arrays = {key.replace("_grad_norm_squared", "_grad_norm"): np.sqrt(value)
              if key.endswith("_grad_norm_squared") else value
              for key, value in measurements.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        np.savez_compressed(file, **arrays)
    return path
