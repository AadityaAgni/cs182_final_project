"""Backward-only orthogonalization of the recurrent Jacobian in BPTT.

The forward pass is the ordinary tanh RNN step  h_t = tanh(u_t + W_hh h_{t-1}).
Ordinary backprop sends the gradient g = ∂loss/∂h_t back through

    J_t = ∂h_t/∂h_{t-1} = diag(1 - h_t^2) W_hh,       grad_{h_{t-1}} = J_t^T g.

Here we replace J_t by its polar factor Q_t = U V^T (J_t = U S V^T, i.e. every singular value
clamped to 1), so grad_{h_{t-1}} = Q_t^T g and ‖grad_{h_{t-1}}‖ = ‖g‖ exactly. The parameter
gradients at step t (W_hh, W_ih, b) keep their true local form, computed from the incoming g.
"""
from dataclasses import dataclass

import torch

# Muon's quintic Newton–Schulz coefficients: pushes every singular value into ~[0.7, 1.2] fast.
NS_QUINTIC = (3.4445, -4.7750, 2.0315)


@dataclass
class OrthConfig:
    # none    plain BPTT
    # svd     exact polar factor U V^T
    # ns      Newton–Schulz polar factor (σ ≳ 1e-4 -> 1, σ ≲ 1e-6 -> 0 in practice)
    # eigh    general spectral map J = U S V^T -> U f(S) V^T, f chosen by `spec` (via eigh of J^T J)
    # rescale keep the true direction J^T g, rescale it to norm ‖g‖ (gain capped at max_gain)
    mode: str = "none"
    spec: str = "polar"  # eigh mode: polar f=1 | ramp f=min(σ/τ, 1) | power f=σ^p
    tau: float = 0.1
    p: float = 0.5
    max_gain: float = float("inf")  # rescale mode: cap on ‖g‖/‖J^T g‖ per step
    every: int = 1  # orthogonalize the Jacobian at timesteps t with t % every == 0
    ns_quintic_steps: int = 8  # fast approximate steps (Muon)
    ns_cubic_steps: int = 5  # refinement steps toward exact orthogonality (σ -> 1)
    agg: str = "sum"  # how the T-s gradient paths reaching h_s combine: sum | mean | rms (see path_weights)
    dtype: str = "float32"  # Newton–Schulz precision: float32 | float16 | bfloat16 (fp16 ~3.5x faster on a 2080 Ti)


def path_weights(agg: str, T: int, t: int) -> tuple[float, float]:
    """Backward scales (local, carried) at timestep t of T.

    The gradient at h_t is a combination of n = T - t paths, one per loss ℓ_t, ..., ℓ_{T-1}:
        g_t = local_scale * ∂ℓ_t/∂h_t + carried_scale * Q_{t+1}^T g_{t+1}
    sum:  weights 1 (plain BPTT).                      g_t = Σ paths
    mean: (1/n, (n-1)/n).                              g_t = (1/n) Σ paths
    rms:  (1/√n, √((n-1)/n)).                          g_t = (1/√n) Σ paths  (‖g_t‖ ~ const if paths independent)
    """
    n = T - t
    if agg == "sum":
        return 1.0, 1.0
    if agg == "mean":
        return 1 / n, (n - 1) / n
    if agg == "rms":
        return n ** -0.5, ((n - 1) / n) ** 0.5
    raise ValueError(f"unknown aggregation {agg!r}")


class ScaleGrad(torch.autograd.Function):
    """Identity forward; multiplies the gradient by `scale` in backward."""

    @staticmethod
    def forward(ctx, x, scale: float):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.scale, None


def polar_svd(J: torch.Tensor) -> torch.Tensor:
    U, _, Vh = torch.linalg.svd(J)
    return U @ Vh


def polar_newton_schulz(J: torch.Tensor, quintic_steps: int = 5, cubic_steps: int = 3) -> torch.Tensor:
    """Batched polar factor of J [..., n, n] via Newton–Schulz; zero singular values stay zero."""
    X = J / (J.flatten(-2).norm(dim=-1)[..., None, None] + 1e-7)  # all σ <= 1
    a, b, c = NS_QUINTIC
    for _ in range(quintic_steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    for _ in range(cubic_steps):
        X = 1.5 * X - 0.5 * (X @ X.mT) @ X
    return X


EIGH_EPS = 1e-3  # fp32 eigh of J^T J can't resolve σ below ~1e-3·σ_max; treat smaller σ as this


def spectral_vjp(J: torch.Tensor, g: torch.Tensor, cfg: OrthConfig) -> torch.Tensor:
    """f(J)^T g for f(J) = U f(S) V^T, using f(J)^T = V diag(f(σ)/σ) V^T J^T. J: [B,H,H], g: [B,H]."""
    lam, V = torch.linalg.eigh(J.mT @ J)
    sigma = lam.clamp_min(0).sqrt().clamp_min(EIGH_EPS)
    if cfg.spec == "polar":
        ratio = 1 / sigma
    elif cfg.spec == "ramp":
        ratio = torch.minimum(sigma / cfg.tau, torch.ones_like(sigma)) / sigma
    elif cfg.spec == "power":
        ratio = sigma ** (cfg.p - 1)
    else:
        raise ValueError(f"unknown spectral map {cfg.spec!r}")
    jg = torch.einsum("bij,bi->bj", J, g)  # J^T g
    return torch.einsum("bjk,bk->bj", V, ratio * torch.einsum("bjk,bj->bk", V, jg))


def polar(J: torch.Tensor, cfg: OrthConfig) -> torch.Tensor:
    if cfg.mode == "svd":
        return polar_svd(J)
    if cfg.mode == "ns":
        return polar_newton_schulz(J, cfg.ns_quintic_steps, cfg.ns_cubic_steps)
    raise ValueError(f"unknown orth mode {cfg.mode!r}")


class OrthBackwardTanhStep(torch.autograd.Function):
    """h = tanh(u + h_prev @ W^T); backward sends polar(J)^T g to h_prev instead of J^T g."""

    @staticmethod
    def forward(ctx, u, h_prev, W, cfg: OrthConfig):
        h = torch.tanh(u + h_prev @ W.T)
        ctx.save_for_backward(h, h_prev, W)
        ctx.cfg = cfg
        return h

    @staticmethod
    def backward(ctx, g):
        h, h_prev, W = ctx.saved_tensors
        d = 1 - h * h  # tanh'(pre-activation), [B, H]
        g_pre = g * d  # ∂loss/∂(pre-activation)
        grad_u = g_pre
        grad_W = g_pre.T @ h_prev
        cfg = ctx.cfg
        if cfg.mode == "rescale":  # true direction, norm of the incoming gradient
            jg = g_pre @ W  # J^T g
            gain = (g.norm(dim=1, keepdim=True) / (jg.norm(dim=1, keepdim=True) + 1e-12)).clamp_max(cfg.max_gain)
            return grad_u, jg * gain, grad_W, None
        J = d[:, :, None] * W[None]  # [B, H, H]
        if cfg.mode == "eigh":
            return grad_u, spectral_vjp(J.float(), g.float(), cfg).to(g.dtype), grad_W, None
        Q = polar(J.to(getattr(torch, cfg.dtype)), cfg).to(g.dtype)
        grad_h_prev = torch.einsum("bij,bi->bj", Q, g)  # Q^T g
        return grad_u, grad_h_prev, grad_W, None
