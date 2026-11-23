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


class _OrthoJacobianLayer(torch.autograd.Function):
    """Forward: h_out = relu(W h + b), exact.
    Backward: dL/dh = Q^T dL/dh_out, where Q = U V^T from the SVD of the per-sample interlayer
    Jacobian J = D W (D = diag(relu'(W h + b))). Every singular value is set to 1, zeros included,
    so Q is orthogonal (semi-orthogonal if non-square). Null-space completion is whatever basis the
    SVD picks. Gradients for W and b stay the true ones."""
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
            U, _, Vh = torch.linalg.svd(mask.unsqueeze(-1) * weight, full_matrices=False)  # J = D W, [B, out, in]
            grad_x = (grad_out.unsqueeze(-2) @ (U @ Vh)).squeeze(-2)
        if ctx.needs_input_grad[1]:
            grad_w = grad_a.transpose(-2, -1) @ x
        if ctx.needs_input_grad[2]:
            grad_b = grad_a.sum(0)
        return grad_x, grad_w, grad_b


class OrthogonalizedMLP(MLP):
    def __init__(self, num_layers: int, dataset: str, ortho_layers: list[int], mode: str = "forward",
                 init: str = "kaiming", width: int | None = None, rtol: float = 1e-6):
        super().__init__(num_layers, dataset, init=init, width=width)
        if mode not in ("forward", "backward"):
            raise ValueError(f"Unknown mode {mode!r}; choose 'forward' or 'backward'")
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
        if self.mode == "forward":
            return self.act(F.linear(x, polar(layer.weight, self.rtol), layer.bias))
        return _OrthoJacobianLayer.apply(x, layer.weight, layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        self.activations = []
        for i, layer in enumerate(self.hidden):
            x = self._layer(i, layer, x)  # post-activation h^(i)
            if x.requires_grad:
                self.activations.append(x)
        return self.readout(x)
