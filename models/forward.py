import math

import torch
import torch.nn.functional as F

from models.model import MLP


def polar(M: torch.Tensor, rtol: float = 1e-6) -> torch.Tensor:
    """((M M^T)^+)^{1/2} M = U_r V_r^T via SVD; singular values below rtol·σ_max are dropped (pseudo-inverse).
    Gradients flow through torch's SVD backward."""
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    keep = (S > rtol * S.amax(dim=-1, keepdim=True)).to(M.dtype)
    return (U * keep.unsqueeze(-2)) @ Vh


class Forward(MLP):
    """Forward-mode orthogonalization of every hidden->hidden layer (not the input projection or readout):

        h^(i) = relu(√2 · polar(W_i) h^(i-1) + b_i),   i >= 1

    √2 is the ReLU gain (as in Kaiming init): ReLU zeroes about half the units, so an isometric W alone would
    shrink activations and gradients by ~√2 per layer. The Jacobian √2·D·polar(W) is isometric only in
    expectation (RMS). Gradients flow through the polar factor into W.
    """

    def __init__(self, num_layers: int, width: int = 512, rtol: float = 1e-6):
        super().__init__(num_layers, width)
        self.rtol = rtol

    def ortho_layer(self, layer, x):
        return F.relu(F.linear(x, polar(layer.weight, self.rtol) * math.sqrt(2), layer.bias))

    def block(self, i, layer, x):
        h = self.ortho_layer(layer, x) if i > 0 else F.relu(layer(x))
        self.record(h)
        return h
