import math

import torch
import torch.nn.functional as F

from models.backward import polar_newton_schulz
from models.model import MLP


def polar(M: torch.Tensor, rtol: float = 1e-6) -> torch.Tensor:
    """((M M^T)^+)^{1/2} M = U_r V_r^T via SVD; singular values below rtol·σ_max are dropped (pseudo-inverse).
    Gradients flow through torch's SVD backward."""
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    keep = (S > rtol * S.amax(dim=-1, keepdim=True)).to(M.dtype)
    return (U * keep.unsqueeze(-2)) @ Vh


class Forward(MLP):
    """Forward-mode orthogonalization of every hidden->hidden layer (not the input projection or readout):

        h^(i) = relu(√2 · Q_i h^(i-1) + b_i),   Q_i = Newton–Schulz polar factor of W_i,   i >= 1

    Q_i is computed by polar_newton_schulz (Frobenius-normalized W_i, 10 quintic + 5 cubic steps, the same routine
    as backward mode), all on the autograd graph, so gradients flow through the iterations into W_i.
    √2 is the ReLU gain (as in Kaiming init): ReLU zeroes about half the units, so an isometric W alone would
    shrink activations and gradients by ~√2 per layer. The Jacobian √2·D·Q is isometric only in expectation (RMS).
    """

    def ortho_layer(self, layer, x):
        return F.relu(F.linear(x, polar_newton_schulz(layer.weight) * math.sqrt(2), layer.bias))

    def block(self, i, layer, x):
        h = self.ortho_layer(layer, x) if i > 0 else F.relu(layer(x))
        self.record(h)
        return h
