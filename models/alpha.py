import torch
import torch.nn as nn
import torch.nn.functional as F

from models.forward import polar
from models.model import MLP


class Alpha(MLP):
    """Alpha-IJO: a residual stream whose branches are orthogonalized and scaled by α_i,

        h^(i) = h^(i-1) + α_i · relu(polar(W_i) h^(i-1) + b_i),    i >= 1

    so the inter-layer Jacobian is I + α_i D_i Q_i with ‖D_i Q_i‖ <= 1, and every singular value of it lies in
    [1 - α_i, 1 + α_i]. With α_i = c / L the gradient-norm ratio across the whole network stays within e^{±c}.
    polar is the same exact-SVD polar factor as forward mode (no √2 gain). α_i is fixed at c / L; the
    AlphaLearned subclass makes it a trainable parameter initialized at c / L.
    """

    learnable = False

    def __init__(self, num_layers: int, width: int = 512, c: float = 1.0):
        super().__init__(num_layers, width)
        alpha = torch.full((num_layers,), c / num_layers)  # entry i scales hidden layer i (entry 0 unused)
        if self.learnable:
            self.alpha = nn.Parameter(alpha)
        else:
            self.register_buffer("alpha", alpha)

    def block(self, i, layer, x):
        if i == 0:
            h = F.relu(layer(x))
        else:
            h = x + self.alpha[i] * F.relu(F.linear(x, polar(layer.weight), layer.bias))
        self.record(h)
        return h

    def epoch_stats(self) -> dict:
        return {f"alpha/h{i}": a for i, a in enumerate(self.alpha.tolist()) if i > 0} if self.learnable else {}


class AlphaLearned(Alpha):
    """Alpha-IJO with a learnable α_i per layer (initialized at c / L, unconstrained)."""

    learnable = True
