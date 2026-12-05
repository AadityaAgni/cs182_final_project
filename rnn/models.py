"""Standard and forward-orthogonalized Elman tanh RNN language models."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from rnn.utils.orthogonal import OrthLinear


def apply_linear(layer, x, weight):
    if isinstance(layer, OrthLinear):
        return layer(x, weight)
    return F.linear(x, weight, layer.bias)


class RNNLayer(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, linear_type=nn.Linear):
        super().__init__()
        self.ih = linear_type(d_in, d_hidden)
        self.hh = linear_type(d_hidden, d_hidden, bias=False)
        bound = 1 / math.sqrt(d_hidden)
        for parameter in self.parameters():
            nn.init.uniform_(parameter, -bound, bound)

    def forward(self, x, input_weight, recurrent_weight, record=False):
        inputs = apply_linear(self.ih, x, input_weight)
        h = x.new_zeros(x.shape[0], self.hh.out_features)
        states = []
        for u in inputs.unbind(dim=1):
            h = torch.tanh(u + apply_linear(self.hh, h, recurrent_weight))
            if record and h.requires_grad:
                h.retain_grad()
            states.append(h)
        return torch.stack(states, dim=1), states


class RNN(nn.Module):
    linear_type = nn.Linear
    orthogonalized = False

    def __init__(self, vocab_size: int, d_embed: int = 128, d_hidden: int = 512,
                 n_layers: int = 1):
        super().__init__()
        if min(vocab_size, d_embed, d_hidden, n_layers) < 1:
            raise ValueError("model dimensions must be positive")
        self.embed = nn.Embedding(vocab_size, d_embed)
        dims = [d_embed] + [d_hidden] * n_layers
        self.layers = nn.ModuleList(RNNLayer(a, b, self.linear_type) for a, b in zip(dims[:-1], dims[1:]))
        self.head = self.linear_type(d_hidden, vocab_size)
        self.activations = []  # [layer][timestep], retained only when monitoring

    def effective_weights(self) -> dict[str, torch.Tensor]:
        return {name: layer.effective_weight() if isinstance(layer, OrthLinear) else layer.weight
                for name, layer in self.named_modules() if isinstance(layer, nn.Linear)}

    def forward(self, tokens: torch.Tensor, weights=None, record=False) -> torch.Tensor:
        if weights is None:
            weights = self.effective_weights()
        self.activations = []
        x = self.embed(tokens)
        for i, layer in enumerate(self.layers):
            x, states = layer(x, weights[f"layers.{i}.ih"], weights[f"layers.{i}.hh"], record)
            if record:
                self.activations.append(states)
        return apply_linear(self.head, x, weights["head"])


class OrthRNN(RNN):
    """Same recurrence as RNN, with OrthLinear for every linear projection."""
    linear_type = OrthLinear
    orthogonalized = True
