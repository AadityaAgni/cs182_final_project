import torch
import torch.nn.functional as F

from models.model import MLP


class Residual(MLP):
    """Residual MLP with a skip around every hidden->hidden layer after the first, added before the ReLU:

        a^(i) = W_i h^(i-1) + b_i + h^(i-1)     i >= 2      (a^(i) = W_i h^(i-1) + b_i for i < 2)
        h^(i) = relu(a^(i))

    This is the old residual_main.py run with residual_sweep.json (skips [i, i+1] for i = 1 .. L-2) and
    scale_residual_init: the weights and biases of every layer that receives a skip are scaled by 1/√L at init.
    The recorded activations (gradient norms, Jacobians) are the pre-activations a^(i), as in the old code.
    """

    post_act = staticmethod(F.relu)

    def __init__(self, num_layers: int, width: int = 512):
        super().__init__(num_layers, width)
        with torch.no_grad():
            for layer in self.hidden[2:]:
                layer.weight.mul_(num_layers ** -0.5)
                layer.bias.mul_(num_layers ** -0.5)

    def block(self, i, layer, x):
        a = layer(x) + x if i >= 2 else layer(x)
        self.record(a)
        return F.relu(a)

    @staticmethod
    def residual_edges(num_layers: int) -> list[list[int]]:
        """The skips as [source, destination] hidden-layer pairs (logged in the run config)."""
        return [[i, i + 1] for i in range(1, num_layers - 1)]
