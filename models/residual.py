import torch
import torch.nn.functional as F

from models.model import MLP


class Residual(MLP):
    """Residual MLP with skips added after ReLU starting at hidden layer index 2:

        h^(i) = relu(W_i h^(i-1) + b_i) + h^(i-1)    i >= 2

    The first two layers are plain ReLU layers. The weights and biases of layers that receive a skip
    are scaled by 1/√L at initialization. Diagnostics record the block output so Jacobians include the skip.
    """

    def __init__(self, num_layers: int, width: int = 512):
        super().__init__(num_layers, width)
        with torch.no_grad():
            for layer in self.hidden[2:]:
                layer.weight.mul_(num_layers ** -0.5)
                layer.bias.mul_(num_layers ** -0.5)

    def block(self, i, layer, x):
        h = F.relu(layer(x))
        if i >= 2:
            h = h + x
        self.record(h)
        return h

    def jacobian_singular_values(self, matrix: torch.Tensor) -> torch.Tensor:
        # Identity skips produce clusters of singular values near 1, which can stall
        # the CUDA Jacobi solver. Use CPU LAPACK for the same diagnostic spectrum.
        return torch.linalg.svdvals(matrix.cpu())

    @staticmethod
    def residual_edges(num_layers: int) -> list[list[int]]:
        """The skips as [source, destination] hidden-layer pairs (logged in the run config)."""
        return [[i, i + 1] for i in range(1, num_layers - 1)]
