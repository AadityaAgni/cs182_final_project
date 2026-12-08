import torch

from models.forward import Forward


def restore_grad_norm(x: torch.Tensor, layer_fn) -> torch.Tensor:
    """out = layer_fn(x) unchanged; in backward, dL/dx is rescaled per sample to ‖dL/dout‖.
    x is aliased first so the rescale only touches the gradient flowing through this layer, and runs before any
    hook the previous layer put on x."""
    if not (torch.is_grad_enabled() and x.requires_grad):
        return layer_fn(x)
    x = x.view_as(x)
    store = {}
    out = layer_fn(x)
    out.register_hook(lambda g: store.__setitem__("norm", g.norm(dim=-1, keepdim=True)))
    x.register_hook(lambda g: g * (store["norm"] / (g.norm(dim=-1, keepdim=True) + 1e-12)))
    return out


class ForwardRescaled(Forward):
    """Forward mode, plus a backward-only per-sample rescale ‖dL/dh^(i-1)‖ := ‖dL/dh^(i)‖ at every orthogonalized
    layer (exact norm preservation; weight gradients stay the true ones given dL/dh^(i))."""

    def ortho_layer(self, layer, x):
        return restore_grad_norm(x, lambda v: super(ForwardRescaled, self).ortho_layer(layer, v))
