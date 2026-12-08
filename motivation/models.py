import torch
import torch.nn as nn
import torch.nn.functional as F

DATASET_CONFIGS = {
    'CIFAR10': {'in_dim': 3*32*32, 'width': 512, 'num_classes': 10}, # https://www.kaggle.com/code/yorkyong/exploring-cifar-10-w-mlp-cnn-resnet#4-%7C-IMPLEMENTING-A-MULTI-LAYER-PERCEPTRON-FOR-CIFAR-10-CLASSIFICATION 
}

class MLP(nn.Module):
    def __init__(self, num_layers: int, dataset: str, init: str = "kaiming", width: int | None = None):
        super().__init__()
        if dataset not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset {dataset!r}; choose from {list(DATASET_CONFIGS)}")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
 
        cfg = DATASET_CONFIGS[dataset]
        self.dataset = dataset
        self.num_layers = num_layers
        self.width = width if width is not None else cfg["width"]  # optional override
        self.activations: list[torch.Tensor] = []
 
        dims = [cfg["in_dim"]] + [self.width] * num_layers
        self.hidden = nn.ModuleList(nn.Linear(d_in, d_out) for d_in, d_out in zip(dims[:-1], dims[1:]))
        self.readout = nn.Linear(self.width, cfg["num_classes"])
        self.act = nn.ReLU()
        self._init_weights(init)
 
    def _init_weights(self, init: str):
        if init == "default":
            return
        for layer in [*self.hidden, self.readout]:
            if init == "kaiming":
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            elif init == "orthogonal":
                nn.init.orthogonal_(layer.weight, gain=nn.init.calculate_gain("relu"))
            else:
                raise ValueError(f"Unknown init {init!r}")
            nn.init.zeros_(layer.bias)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        self.activations = []
        for layer in self.hidden:
            x = self.act(layer(x))  # post-activation h^(l)
            if x.requires_grad:
                self.activations.append(x)
        return self.readout(x)


def polar(M: torch.Tensor, rtol: float = 1e-6) -> torch.Tensor:
    """((M M^T)^+)^{1/2} M = U_r V_r^T  (batched over leading dims)."""
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    keep = (S > rtol * S.amax(dim=-1, keepdim=True)).to(M.dtype)  # pseudo-inverse: drop ~0 singular values
    return (U * keep.unsqueeze(-2)) @ Vh


NS_QUINTIC = (3.4445, -4.7750, 2.0315)  # Muon's quintic Newton–Schulz coefficients
NS_DTYPE = torch.bfloat16  # quintic-step dtype, as in Muon (fast, ~1e-2 error); float32 is ~exact but ~2x slower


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


class _OrthoJacobianLayer(torch.autograd.Function):
    """Forward: h_out = relu(W h + b), exact.
    Backward: dL/dh = Q^T dL/dh_out, where Q ≈ U_r V_r^T is the polar factor of the per-sample
    interlayer Jacobian J = D W (D = diag(relu'(W h + b))), computed by Newton–Schulz
    (polar_newton_schulz). Every nonzero singular value is set to 1; exactly-zero ones (dead ReLU
    rows) stay 0; grad_x is then rescaled to ‖grad_out‖ per sample so the norm is preserved.
    Gradients for W and b stay the true ones."""
    generate_vmap_rule = True  # monitor.get_jacobian uses is_grads_batched=True (vmap)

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
        mask = (h > 0).to(grad_out.dtype)                                   # relu'(a)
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


# OrthogonalizedMLP modes:
#   forward           relu(√2·polar(W) h + b)    J = √2 D Q    isometric only in expectation (RMS)
#   forward_rescaled  forward, plus backward-only per-sample rescale ‖dL/dh_in‖ := ‖dL/dh_out‖
#                     (exact norm preservation; weight grads stay true given dL/dh_out)
#   backward          relu forward, Jacobian replaced by polar(D W) in backward only (_OrthoJacobianLayer)
ORTHO_MODES = ("forward", "forward_rescaled", "backward")


def restore_grad_norm(x: torch.Tensor, layer_fn) -> torch.Tensor:
    """out = layer_fn(x) unchanged; in backward, dL/dx is rescaled per sample to ‖dL/dout‖.
    x is aliased first so the rescale only touches the gradient flowing through this layer, and runs
    before any hook the previous layer put on x."""
    if not (torch.is_grad_enabled() and x.requires_grad):
        return layer_fn(x)
    x = x.view_as(x)
    store = {}
    out = layer_fn(x)
    out.register_hook(lambda g: store.__setitem__("norm", g.norm(dim=-1, keepdim=True)))
    x.register_hook(lambda g: g * (store["norm"] / (g.norm(dim=-1, keepdim=True) + 1e-12)))
    return out


class OrthogonalizedMLP(MLP):
    def __init__(self, num_layers: int, dataset: str, ortho_layers: list[int], mode: str = "forward",
                 init: str = "kaiming", width: int | None = None, rtol: float = 1e-6):
        super().__init__(num_layers, dataset, init=init, width=width)
        if mode not in ORTHO_MODES:
            raise ValueError(f"Unknown mode {mode!r}; choose from {ORTHO_MODES}")
        bad = [i for i in ortho_layers if not 0 <= i < num_layers]
        if bad:
            raise ValueError(f"ortho_layers {bad} out of range [0, {num_layers})")
        self.ortho_layers = frozenset(ortho_layers)
        self.mode = mode
        self.rtol = rtol

    def _layer(self, i: int, layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        """h^(i) = relu(W h^(i-1) + b), orthogonalized per self.mode if i is selected."""
        if i not in self.ortho_layers:
            return self.act(layer(x))
        if self.mode in ("forward", "forward_rescaled"):
            # √2 = ReLU gain (as in Kaiming init): ReLU zeroes ~half the units, so an isometric W alone
            # would shrink activations and gradients by ~√2 per layer.
            W = polar(layer.weight, self.rtol) * nn.init.calculate_gain("relu")
            fn = lambda v: self.act(F.linear(v, W, layer.bias))
            return restore_grad_norm(x, fn) if self.mode == "forward_rescaled" else fn(x)
        return _OrthoJacobianLayer.apply(x, layer.weight, layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        self.activations = []
        for i, layer in enumerate(self.hidden):
            x = self._layer(i, layer, x)  # post-activation h^(i)
            if x.requires_grad:
                self.activations.append(x)
        return self.readout(x)


ALPHA_REALIZATIONS = ("analytical", "learned", "learned_sigmoid", "analytical_weak")
ALPHA_MODES = tuple(f"alpha_{r}" for r in ALPHA_REALIZATIONS)  # mode strings used by main.py / lr_sweep.py


class AlphaResidualMLP(MLP):
    """alpha-mode: h^(l+1) = h^(l) + α^(l) relu(Q^(l) h^(l) + b^(l)) on hidden[1:], with
    Q^(l) = polar(W^(l)) by Newton–Schulz on the graph (no √2 gain). hidden[0] (in_dim -> width
    projection) stays a plain relu layer and the readout is unchanged, since neither is square.

    Layer Jacobian I + α D Q has σ ∈ [1 - α, 1 + α] (Q exactly orthogonal; NS_DTYPE=bf16 gives Q
    to ~1e-2), so ‖dL/dh^(l)‖ / ‖dL/dh^(L)‖ ∈ [∏(1 - α), ∏(1 + α)] while α < 1.

    Realizations (L = num_layers):
      analytical       α^(l) = c / L, fixed
      learned          α^(l) trainable directly, one scalar per layer, initialized to c / L; unbounded
                       (the bound only holds while every α^(l) stays in [0, 1)).
      learned_sigmoid  α^(l) = sigmoid(θ^(l)), one trainable θ per layer, initialized so α^(l) = c / L;
                       always in (0, 1), so the bound always holds.
      analytical_weak  α^(l) = c, fixed
    """

    def __init__(self, num_layers: int, dataset: str, realization: str = "analytical", c: float = 1.0,
                 init: str = "kaiming", width: int | None = None):
        super().__init__(num_layers, dataset, init=init, width=width)
        if realization not in ALPHA_REALIZATIONS:
            raise ValueError(f"Unknown realization {realization!r}; choose from {ALPHA_REALIZATIONS}")
        self.realization, self.c = realization, c
        alpha0 = c if realization == "analytical_weak" else c / num_layers
        alpha0 = torch.full((num_layers - 1,), float(alpha0))  # one per residual layer hidden[1:]
        if realization == "learned_sigmoid":
            if not 0 < alpha0[0] < 1:
                raise ValueError(f"learned_sigmoid needs 0 < c/L < 1, got c/L = {alpha0[0].item():g}")
            self.alpha_logits = nn.Parameter(torch.logit(alpha0))
        elif realization == "learned":
            self.alpha_values = nn.Parameter(alpha0)
        else:
            self.register_buffer("alpha_values", alpha0)

    @property
    def alphas(self) -> torch.Tensor:
        if self.realization == "learned_sigmoid":
            return torch.sigmoid(self.alpha_logits)
        return self.alpha_values

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        self.activations = []
        for i, layer in enumerate(self.hidden):
            if i == 0:
                x = self.act(layer(x))
            else:
                Q = polar_newton_schulz(layer.weight)
                x = x + self.alphas[i - 1] * self.act(F.linear(x, Q, layer.bias))
            if x.requires_grad:
                self.activations.append(x)  # h^(i)
        return self.readout(x)


def normalize_residuals(num_layers: int, residuals: object) -> list[tuple[int, int]]:
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError("num_layers must be a positive integer")
    if not isinstance(residuals, (list, tuple)):
        raise ValueError("residuals must be a list of [source, destination] pairs")

    edges = set()
    for edge in residuals:
        if (not isinstance(edge, (list, tuple)) or len(edge) != 2
                or any(type(index) is not int for index in edge)):
            raise ValueError(f"Invalid residual {edge!r}: expected two integer indices")
        source, destination = edge
        if not 0 <= source < destination < num_layers:
            raise ValueError(f"Invalid residual {edge!r}: require 0 <= source < destination < {num_layers}")
        if (source, destination) in edges:
            raise ValueError(f"Duplicate residual {edge!r}")
        edges.add((source, destination))
    return sorted(edges)


class ResidualMLP(nn.Module):
    """MLP with optional skips from a hidden output to a later pre-activation."""

    def __init__(self, num_layers: int, dataset: str, init: str = "kaiming", width: int | None = None,
                 *, residuals: list[list[int] | tuple[int, int]] | None = None,
                 scale_residual_init: bool = False):
        super().__init__()
        if dataset not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset {dataset!r}; choose from {list(DATASET_CONFIGS)}")
        edges = normalize_residuals(num_layers, () if residuals is None else residuals)
        self.residual_sources = {source for source, _ in edges}
        self.residuals_by_destination: dict[int, list[int]] = {}
        for source, destination in edges:
            self.residuals_by_destination.setdefault(destination, []).append(source)
        self.scale_residual_init = scale_residual_init

        cfg = DATASET_CONFIGS[dataset]
        self.dataset = dataset
        self.num_layers = num_layers
        self.width = width if width is not None else cfg["width"]  # optional override
        self.activations: list[torch.Tensor] = []

        dims = [cfg["in_dim"]] + [self.width] * num_layers
        self.hidden = nn.ModuleList(nn.Linear(d_in, d_out) for d_in, d_out in zip(dims[:-1], dims[1:]))
        self.readout = nn.Linear(self.width, cfg["num_classes"])
        self.act = nn.ReLU()
        self._init_weights(init)

    def _init_weights(self, init: str):
        if init not in {"default", "kaiming", "orthogonal"}:
            raise ValueError(f"Unknown init {init!r}")
        if init != "default":
            for layer in [*self.hidden, self.readout]:
                if init == "kaiming":
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                else:
                    nn.init.orthogonal_(layer.weight, gain=nn.init.calculate_gain("relu"))
                nn.init.zeros_(layer.bias)

        if self.scale_residual_init:
            scale = self.num_layers ** -0.5
            with torch.no_grad():
                for destination in self.residuals_by_destination:
                    layer = self.hidden[destination]
                    layer.weight.mul_(scale)
                    layer.bias.mul_(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        self.activations = []
        residual_outputs: dict[int, torch.Tensor] = {}
        for index, layer in enumerate(self.hidden):
            a = layer(x)
            for source in self.residuals_by_destination.get(index) or ():
                a = a + residual_outputs[source]
            if a.requires_grad:
                self.activations.append(a)
            x = self.act(a)
            if index in self.residual_sources:
                residual_outputs[index] = x
        return self.readout(x)
