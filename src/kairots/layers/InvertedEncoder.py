"""Noncausal full-attention and positionwise feed-forward encoder block."""

from typing import Literal

import torch
from torch import Tensor, nn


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
        self.feedforward = _FeedForward(d_model=d_model, d_ff=d_ff)
        self.attention_norm = nn.LayerNorm(d_model)
        self.feedforward_norm = nn.LayerNorm(d_model)
        self.activation = (
            torch.nn.functional.gelu
            if activation == "gelu"
            else torch.nn.functional.relu
        )

    def forward(self, *, features: Tensor) -> Tensor:
        attended = self.attention(queries=features, keys=features, values=features)
        hidden = self.attention_norm(features + self.dropout(attended))
        projected = self.feedforward.expand(hidden.transpose(1, 2))
        projected = self.dropout(self.activation(projected))
        projected = self.dropout(self.feedforward.contract(projected).transpose(1, 2))
        return self.feedforward_norm(hidden + projected)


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


class _FeedForward(nn.Module):
    """Kernel-1 convolutions d_model -> d_ff (`expand`) -> d_model (`contract`)."""

    def __init__(self, *, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.expand = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.contract = nn.Conv1d(d_ff, d_model, kernel_size=1)
