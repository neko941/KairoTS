"""Noncausal full-attention and positionwise feed-forward encoder block."""

from typing import Literal

import torch
from torch import Tensor, nn

from kairots.layers.FeedForward import FeedForward


class InvertedEncoder(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        d_ff: int,
        attention_heads: int,
        dropout: float,
        activation: Literal["gelu", "relu"],
        attention: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.attention = (
            _FullAttention(d_model=d_model, heads=attention_heads, dropout=dropout)
            if attention is None
            else attention
        )
        self.dropout = nn.Dropout(dropout)
        self.feedforward = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            convolution=True,
        )
        self.attention_norm = nn.LayerNorm(d_model)
        self.feedforward_norm = nn.LayerNorm(d_model)

    def forward(self, *, features: Tensor) -> Tensor:
        attended = self.attention(queries=features, keys=features, values=features)
        hidden = self.attention_norm(features + self.dropout(attended))
        return self.feedforward_norm(hidden + self.feedforward(hidden))


class _FullAttention(nn.Module):
    """Scaled dot-product attention over all tokens, with dropout on the weights."""

    def __init__(self, *, d_model: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, *, queries: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        batch_size, token_count, model_width = queries.shape
        head_width = model_width // self.heads

        def split_heads(*, projected: Tensor) -> Tensor:
            return projected.reshape(batch_size, -1, self.heads, head_width).transpose(
                1, 2
            )

        query = split_heads(projected=self.query(queries))
        key = split_heads(projected=self.key(keys))
        value = split_heads(projected=self.value(values))
        weights = torch.softmax(
            query @ key.transpose(-2, -1) / (head_width**0.5), dim=-1
        )
        attended = (self.dropout(weights) @ value).transpose(1, 2)
        return self.output(attended.reshape(batch_size, token_count, model_width))
