"""Recurrent layer, feed-forward and residual projection of the xLSTM Large design (xLSTM-7B, TiRex, TiRex-2).

Title: xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference
Authors: Beck et al.
Venue: International Conference on Machine Learning, 2025
DOI: none
Preprint: arXiv:2503.13427
Code: https://github.com/NX-AI/tirex-2/tree/b8fc1fde0e70adf8d5d914d7c22f0031250be71a
ID: none
Family: Layer
Tasks: Forecasting

The block is `x + cell(norm(x))`, then `x + SwiGLU(norm(x))`, with RMSNorm (epsilon 1e-6) and no convolution.
Details the papers leave open follow the Apache-licensed TiRex-2 code: initial values, soft gate cap, SiLU in the residual projection.
"""

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.kernels.mlstm import mlstm
from kairots.layers.MultiHeadLayerNorm import MultiHeadLayerNorm
from kairots.layers.sLSTM import sLSTM

GATE_CAP = 15.0


class mLSTMLarge(nn.Module):
    """mLSTM at the model width: queries and keys at half width, values and output gate at full width."""

    def __init__(self, *, d_model: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        half = d_model // 2
        self.splits = [half, half, d_model, d_model, heads, heads]
        # Queries, keys, values, output gate, input gate and forget gate, in that order.
        self.projection = nn.Linear(d_model, sum(self.splits))
        self.output_norm = MultiHeadLayerNorm(
            width=d_model, heads=heads, residual_weight=False, epsilon=1e-6
        )
        self.output_projection = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.projection.weight[-2 * heads :].zero_()
            self.projection.bias.zero_()
            self.projection.bias[-2 * heads : -heads].normal_(std=0.1)
            self.projection.bias[-heads:].copy_(torch.linspace(3.0, 6.0, heads))

    def forward(self, *, features: Tensor) -> Tensor:
        parts = self.projection(features).split(self.splits, dim=-1)
        queries, keys, values = (
            part.unflatten(-1, (self.heads, -1)).transpose(1, 2) for part in parts[:3]
        )
        input_gate, forget_gate = (
            (GATE_CAP * torch.tanh(part / GATE_CAP)).transpose(1, 2)
            for part in parts[4:]
        )
        hidden = mlstm(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
        )
        hidden = self.output_norm(features=hidden).transpose(1, 2).flatten(2)
        return self.output_projection(torch.sigmoid(parts[3]) * hidden)


class SwiGLU(nn.Module):
    """Gated feed-forward whose width is 8/3 of `d_model`, rounded up to a multiple of 64."""

    def __init__(self, *, d_model: int) -> None:
        super().__init__()
        hidden = math.ceil(d_model * 2.6667 / 64) * 64
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.expand = nn.Linear(d_model, hidden, bias=False)
        self.contract = nn.Linear(hidden, d_model, bias=False)

    def forward(self, *, features: Tensor) -> Tensor:
        return self.contract(
            functional.silu(self.gate(features)) * self.expand(features)
        )


class ResidualProjection(nn.Module):
    """Two-layer SiLU network plus a linear shortcut, used for the input and the output patches."""

    def __init__(
        self, *, in_width: int, hidden: int, out_width: int, dropout: float
    ) -> None:
        super().__init__()
        self.expand = nn.Linear(in_width, hidden)
        self.contract = nn.Linear(hidden, out_width)
        self.shortcut = nn.Linear(in_width, out_width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, *, features: Tensor) -> Tensor:
        hidden = self.contract(functional.silu(self.expand(features)))
        return self.dropout(hidden) + self.shortcut(features)


class xLSTMLargeBlock(nn.Module):
    """One pre-RMSNorm block; the rows in `reverse` also run through the same cell backwards in time."""

    def __init__(
        self,
        *,
        cell: Literal["sLSTM", "mLSTM"],
        d_model: int,
        heads: int,
        block_index: int,
        block_count: int,
        forget_gate_clip: float | None = None,
        bidirectional: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.xlstm_norm = nn.RMSNorm(d_model, eps=1e-6)
        if cell == "sLSTM":
            recurrent = sLSTM(
                d_model=d_model,
                heads=heads,
                conv1d_kernel_size=0,
                forget_gate_clip=forget_gate_clip,
                block_index=block_index,
                block_count=block_count,
            )
            recurrent.group_norm.epsilon = 1e-6
            self.xlstm: sLSTM | mLSTMLarge = recurrent
        else:
            self.xlstm = mLSTMLarge(d_model=d_model, heads=heads)
        self.merge = (
            nn.Linear(2 * d_model, d_model, bias=False) if bidirectional else None
        )
        self.dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.feedforward = SwiGLU(d_model=d_model)

    def forward(self, *, features: Tensor, reverse: Tensor | None = None) -> Tensor:
        normalized = self.xlstm_norm(features)
        hidden = self.xlstm(features=normalized)
        if self.merge is not None and reverse is not None and reverse.numel():
            backward = self.xlstm(features=normalized[reverse].flip(1)).flip(1)
            merged = self.merge(torch.cat([hidden[reverse], backward], dim=-1))
            hidden = hidden.index_copy(
                0, reverse, self.dropout(merged).to(hidden.dtype)
            )
        features = features + hidden
        return features + self.feedforward(features=self.feedforward_norm(features))
