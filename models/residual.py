import torch
import torch.nn.functional as F

from models.model import MLP


class Residual(MLP):
    """Residual MLP with a skip around every hidden->hidden layer (the paper's form, Sec. 3.1):

        h^(i) = h^(i-1) + relu(W_i h^(i-1) + b_i),    i >= 1

    so the inter-layer Jacobian is I + D_i W_i. The branch weights and biases are scaled by 1/√L at init (on top of
    Kaiming): without it the stream grows ~2x per block at init (~1e14x over 64 layers). The recorded activations
    are the stream h^(i), as for every other method.
    """

    def __init__(self, num_layers: int, width: int = 512):
        super().__init__(num_layers, width)
        with torch.no_grad():
            for layer in self.hidden[1:]:
                layer.weight.mul_(num_layers ** -0.5)
                layer.bias.mul_(num_layers ** -0.5)

    def block(self, i, layer, x):
        h = x + F.relu(layer(x)) if i > 0 else F.relu(layer(x))
        self.record(h)
        return h

    @staticmethod
    def residual_edges(num_layers: int) -> list[list[int]]:
        """The skips as [source, destination] hidden-layer pairs (logged in the run config)."""
        return [[i - 1, i] for i in range(1, num_layers)]
