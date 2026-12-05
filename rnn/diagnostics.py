"""Backprop-through-time diagnostics: hidden-state gradient norms and recurrent Jacobian spectra.

Saved per diagnostic step as an .npz with, for each layer l:
    grad_norm_l{l}        [T]          ‖∂loss/∂h_t‖ over the whole batch, for every t
    jac_sv_l{l}           [T, H]       singular values of the one-step Jacobian ∂h_t/∂h_{t-1} (example 0)
    prod_sv_l{l}          [n_lags, H]  singular values of ∂h_T/∂h_{T-k} (example 0) at k = lags
    lags                  [n_lags]
"""
from pathlib import Path

import numpy as np
import torch


def retain_hidden_grads(model):
    """Call after a forward pass with record=True and before backward()."""
    for layer_states in model.hidden_states:
        for h in layer_states:
            h.retain_grad()


def log_spaced_lags(T: int) -> list[int]:
    lags, k = [], 1
    while k < T:
        lags.append(k)
        k *= 2
    return lags + [T - 1] if T - 1 not in lags else lags


@torch.no_grad()
def collect(model, example: int = 0) -> dict[str, np.ndarray]:
    out = {}
    for l, (layer, states) in enumerate(zip(model.layers, model.hidden_states)):
        hs = torch.stack(states, dim=1)  # [B, T, H]
        grads = torch.stack([h.grad for h in states], dim=1)  # [B, T, H]
        out[f"grad_norm_l{l}"] = grads.flatten(2).pow(2).sum(dim=(0, 2)).sqrt().float().cpu().numpy()

        W = layer.hh.weight.float()  # [H, H]
        d = 1 - hs[example].float() ** 2  # tanh'(pre-activation) = 1 - h_t^2, [T, H]
        J = d[:, :, None] * W[None]  # J_t = diag(1 - h_t^2) W_hh, [T, H, H]
        out[f"jac_sv_l{l}"] = torch.linalg.svdvals(J).cpu().numpy()

        # ∂h_T/∂h_{T-k} = J_T J_{T-1} ... J_{T-k+1}
        T = J.shape[0]
        lags = log_spaced_lags(T)
        P, prods = torch.eye(W.shape[0], device=W.device), []
        for k in range(1, T):
            P = P @ J[T - k]
            if k in lags:
                prods.append(torch.linalg.svdvals(P))
        out[f"prod_sv_l{l}"] = torch.stack(prods).cpu().numpy()
        out["lags"] = np.array(lags)
    return out


def save(diag: dict[str, np.ndarray], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez_compressed(f, **diag)
    return path
