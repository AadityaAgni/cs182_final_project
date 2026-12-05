"""Vanilla (Elman) tanh RNN language model with an explicit time loop.

The recurrence is written by hand (not nn.RNN/cuDNN) so every hidden state h_t is an
autograd node we can inspect, and so the step function can later be swapped for an
orthogonalized-Jacobian variant.

    h_t = tanh(W_ih x_t + W_hh h_{t-1} + b)
    dh_t/dh_{t-1} = diag(1 - h_t^2) W_hh
"""
import math

import torch
import torch.nn as nn

from rnn.orth import OrthBackwardTanhStep, OrthConfig, ScaleGrad, path_weights


class TanhRNNLayer(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, init: str = "default"):
        super().__init__()
        self.d_hidden = d_hidden
        self.ih = nn.Linear(d_in, d_hidden)
        self.hh = nn.Linear(d_hidden, d_hidden, bias=False)
        self.orth = OrthConfig()  # backward-only Jacobian orthogonalization; mode "none" = plain BPTT
        self._init(init)

    def _init(self, init: str):
        k = 1 / math.sqrt(self.d_hidden)
        if init == "default":  # matches torch.nn.RNN
            for p in self.parameters():
                nn.init.uniform_(p, -k, k)
        elif init == "orthogonal":
            nn.init.uniform_(self.ih.weight, -k, k)
            nn.init.zeros_(self.ih.bias)
            nn.init.orthogonal_(self.hh.weight)
        else:
            raise ValueError(f"unknown init {init!r}")

    def step(self, u_t: torch.Tensor, h: torch.Tensor, t: int = 0) -> torch.Tensor:
        """u_t: precomputed input projection W_ih x_t + b, shape [B, H]."""
        if self.orth.mode != "none" and torch.is_grad_enabled() and t % self.orth.every == 0:
            return OrthBackwardTanhStep.apply(u_t, h, self.hh.weight, self.orth)
        return torch.tanh(u_t + self.hh(h))

    def forward(self, x: torch.Tensor, h0: torch.Tensor, record: list | None = None):
        """x: [B, T, d_in] -> outputs [B, T, H], final h. Appends each h_t to `record` if given."""
        u = self.ih(x)  # one big matmul for every timestep's input term
        T = x.shape[1]
        reweight = self.orth.agg != "sum" and torch.is_grad_enabled()
        h, outs = h0, []
        for t in range(T):
            if reweight and t > 0:  # carried edge h_{t-1} -> h_t: weight seen from h_{t-1}
                h = ScaleGrad.apply(h, path_weights(self.orth.agg, T, t - 1)[1])
            h = self.step(u[:, t], h, t)
            if record is not None:
                record.append(h)
            # local edge h_t -> output at t (head, or the next layer)
            outs.append(ScaleGrad.apply(h, path_weights(self.orth.agg, T, t)[0]) if reweight else h)
        return torch.stack(outs, dim=1), h


class RNNLM(nn.Module):
    def __init__(self, vocab_size: int, d_embed: int = 256, d_hidden: int = 512, n_layers: int = 1,
                 dropout: float = 0.0, init: str = "default"):
        super().__init__()
        self.n_layers, self.d_hidden = n_layers, d_hidden
        self.embed = nn.Embedding(vocab_size, d_embed)
        dims = [d_embed] + [d_hidden] * n_layers
        self.layers = nn.ModuleList(TanhRNNLayer(a, b, init) for a, b in zip(dims[:-1], dims[1:]))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_hidden, vocab_size)
        # hidden_states[l][t] = h_t of layer l from the last forward pass with record=True
        self.hidden_states: list[list[torch.Tensor]] = []

    def forward(self, idx: torch.Tensor, h0: list[torch.Tensor] | None = None, record: bool = False):
        B = idx.shape[0]
        if h0 is None:
            h0 = [idx.new_zeros(B, self.d_hidden, dtype=self.embed.weight.dtype) for _ in self.layers]
        self.hidden_states = [[] for _ in self.layers] if record else []
        x, h_final = self.drop(self.embed(idx)), []
        for l, layer in enumerate(self.layers):
            x, h = layer(x, h0[l], self.hidden_states[l] if record else None)
            x = self.drop(x)
            h_final.append(h)
        return self.head(x), h_final

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = 50):
        logits, h = self(idx)
        logits = logits[:, -1]
        out = [idx]
        for _ in range(max_new_tokens):
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
            out.append(nxt)
            logits, h = self(nxt, h)
            logits = logits[:, -1]
        return torch.cat(out, dim=1)
