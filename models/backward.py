import torch
import torch.nn.functional as F

from models.model import MLP

NS_QUINTIC = (3.4445, -4.7750, 2.0315)  # Muon's quintic Newton–Schulz coefficients
NS_DTYPE = torch.bfloat16  # quintic-step dtype, as in Muon; main.py switches to float16 on pre-Ampere GPUs (T4)


def polar_newton_schulz(M: torch.Tensor, quintic_steps: int = 10, cubic_steps: int = 5) -> torch.Tensor:
    """Approximate polar factor U_r V_r^T of M [..., m, n] with matmuls only (much faster than batched SVD).

    Quintic steps (in NS_DTYPE) push every non-negligible singular value into ~[0.7, 1.2]; cubic steps (fp32)
    refine them to 1. Exactly-zero singular values stay 0, and ones below ~1e-5·‖M‖_F stay < 1.
    """
    if M.shape[-2] > M.shape[-1]:  # iterate on the wide orientation (smaller Gram matrix)
        return polar_newton_schulz(M.mT, quintic_steps, cubic_steps).mT
    dtype = M.dtype
    X = M.float()
    X = X / (X.flatten(-2).norm(dim=-1)[..., None, None] + 1e-7)  # all σ <= 1
    a, b, c = NS_QUINTIC
    X = X.to(NS_DTYPE)
    for _ in range(quintic_steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    X = X.float()
    for _ in range(cubic_steps):
        X = 1.5 * X - 0.5 * (X @ X.mT) @ X
    return X.to(dtype)


class OrthoJacobianLayer(torch.autograd.Function):
    """Forward: h_out = relu(W h + b), exact.
    Backward: dL/dh = Q^T dL/dh_out, where Q ≈ U_r V_r^T is the polar factor of the per-sample interlayer Jacobian
    J = D W (D = diag(relu'(W h + b))), computed by Newton–Schulz. Every nonzero singular value is set to 1;
    exactly-zero ones (dead ReLU rows) stay 0; grad_x is then rescaled to ‖grad_out‖ per sample so the norm is
    preserved. Gradients for W and b stay the true ones."""

    generate_vmap_rule = True  # the Jacobian logging uses is_grads_batched=True (vmap)

    @staticmethod
    def forward(x, weight, bias):
        return F.relu(F.linear(x, weight, bias))

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, weight, _ = inputs
        ctx.save_for_backward(x, weight, output)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, h = ctx.saved_tensors
        mask = (h > 0).to(grad_out.dtype)  # relu'(a)
        grad_a = grad_out * mask
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:
            Q = polar_newton_schulz(mask.unsqueeze(-1) * weight)  # polar factor of J = D W, [B, out, in]
            grad_x = (grad_out.unsqueeze(-2) @ Q).squeeze(-2)
            # Q zeroes the dead-ReLU directions (~half), which would shrink ‖g‖ by ~√2 per layer;
            # restore ‖grad_x‖ = ‖grad_out‖ per sample, as the full orthogonal U V^T would.
            grad_x = grad_x * (grad_out.norm(dim=-1, keepdim=True) / (grad_x.norm(dim=-1, keepdim=True) + 1e-12))
        if ctx.needs_input_grad[1]:
            grad_w = grad_a.transpose(-2, -1) @ x
        if ctx.needs_input_grad[2]:
            grad_b = grad_a.sum(0)
        return grad_x, grad_w, grad_b


class Backward(MLP):
    """Backward-mode orthogonalization: the forward pass is the plain ReLU MLP; in the backward pass every
    hidden->hidden Jacobian (i >= 1) is replaced by the polar factor of D W (OrthoJacobianLayer)."""

    def block(self, i, layer, x):
        h = OrthoJacobianLayer.apply(x, layer.weight, layer.bias) if i > 0 else F.relu(layer(x))
        self.record(h)
        return h
