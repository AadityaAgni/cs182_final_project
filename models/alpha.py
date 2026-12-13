import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backward import polar_newton_schulz
from models.model import MLP


class Alpha(MLP):
    """Alpha-IJO (ported from the alpha-mode branch): a residual stream with orthogonalized, α-scaled branches

        h^(i) = h^(i-1) + α_i · relu(Q_i h^(i-1) + b_i),    i >= 1,    Q_i = polar(W_i) by Newton–Schulz on the graph

    (no √2 gain). hidden[0] (in_dim -> width projection) stays a plain relu layer and the readout is unchanged.
    The layer Jacobian I + α D Q has σ ∈ [1 - α, 1 + α] (Q orthogonal up to the bf16/fp16 Newton–Schulz error),
    so ‖dL/dh^(l)‖ / ‖dL/dh^(L)‖ ∈ [∏(1 - α), ∏(1 + α)] while every α stays in [0, 1).

    Realizations (L = num_layers), one subclass each:
      alpha_analytical       α_i = c / L, fixed
      alpha_analytical_weak  α_i = c, fixed
      alpha_learned          α_i trainable directly, initialized to c / L; unbounded (the bound only holds while
                             every α_i stays in [0, 1))
      alpha_learned_sigmoid  α_i = sigmoid(θ_i), θ_i trainable, initialized so α_i = c / L; always in (0, 1)
    """

    realization = "analytical"

    def __init__(self, num_layers: int, width: int = 512, c: float = 1.0):
        super().__init__(num_layers, width)
        self.c = c
        alpha0 = c if self.realization == "analytical_weak" else c / num_layers
        alpha0 = torch.full((num_layers - 1,), float(alpha0))  # one per residual layer hidden[1:]
        if self.realization == "learned_sigmoid":
            if not 0 < alpha0[0] < 1:
                raise ValueError(f"learned_sigmoid needs 0 < c/L < 1, got c/L = {alpha0[0].item():g}")
            self.alpha_logits = nn.Parameter(torch.logit(alpha0))
        elif self.realization == "learned":
            self.alpha_values = nn.Parameter(alpha0)
        else:
            self.register_buffer("alpha_values", alpha0)

    @property
    def alphas(self) -> torch.Tensor:
        if self.realization == "learned_sigmoid":
            return torch.sigmoid(self.alpha_logits)
        return self.alpha_values

    def block(self, i, layer, x):
        if i == 0:
            h = F.relu(layer(x))
        else:
            h = x + self.alphas[i - 1] * F.relu(F.linear(x, polar_newton_schulz(layer.weight), layer.bias))
        self.record(h)
        return h

    def step_stats(self) -> dict:
        return {f"alpha/l{l + 1}": a for l, a in enumerate(self.alphas.tolist())}


class AlphaAnalyticalWeak(Alpha):
    realization = "analytical_weak"


class AlphaLearned(Alpha):
    realization = "learned"


class AlphaLearnedSigmoid(Alpha):
    realization = "learned_sigmoid"
