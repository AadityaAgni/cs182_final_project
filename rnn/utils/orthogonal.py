"""Linear layers with a differentiable polar projection in the forward pass."""
import torch
from torch import nn
from torch.nn import functional as F


def polar(weight: torch.Tensor, rtol: float = 1e-6) -> torch.Tensor:
    """W (W.T W)^(-1/2), using thin SVD and the MLP's pseudoinverse cutoff."""
    u, s, vh = torch.linalg.svd(weight, full_matrices=False)
    keep = (s > rtol * s.max()).to(weight.dtype)
    return (u * keep.unsqueeze(0)) @ vh


class OrthLinear(nn.Linear):
    """Ordinary Linear API, but projects W before applying it.

    A prepared weight can be supplied to reuse the same projection across
    timesteps/microbatches. It must be refreshed after each optimizer update.
    """
    def effective_weight(self) -> torch.Tensor:
        return polar(self.weight)

    def forward(self, x: torch.Tensor, weight=None) -> torch.Tensor:
        if weight is None:
            weight = self.effective_weight()
        return F.linear(x, weight, self.bias)
