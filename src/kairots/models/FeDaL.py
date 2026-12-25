"""Reconstruct masked patches with the Transformer that FeDaL pretrains.

Title: FeDaL: Federated Dataset Learning for General Time Series Foundation Models
Authors: Chen et al.
Venue: International Conference on Learning Representations, 2026
DOI: none
Preprint: arXiv:2508.04045v2
Code: https://github.com/shengchaochen82/FeDaL/tree/fe0215a82a536cd9bc7a7a2aa889690c0c61a308
ID: 2024
Family: Model > Transformer > Patch tokens
Tasks: Forecasting
OpenReview: https://openreview.net/forum?id=HK6t5x5gJq

Every channel is one series, and all channels share the network.
A linear layer without bias turns each patch into a token.
`encoder_layers` post-norm Transformer layers follow, then a normalization and a dropout and linear head that writes every patch back.

The paper and the published code describe different backbones, and the options cover both:

| Option | Paper (default) | Code |
|---|---|---|
| `causal` | `true`: a patch sees itself and earlier patches (decoder-only) | `false` |
| `position` | `"learned"`: added to the tokens | `"rotary"`: turns queries and keys in every layer |
| `norm` | `"layer"` after the last layer | `"batch"` |

The paper does not say how tokens are normalized, so the layers keep the code's post-norm LayerNorm.

The task is `MaskedPatches`, whose `patch_length` and `stride` must match the model's.
Forecasting runs start from a pretrained model with the `Pretrained` initializer and a new linear head over all tokens.
The published code has no downstream part; the head is PatchTST's, which the paper's pretraining follows.
"""

from dataclasses import dataclass
from typing import Annotated, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.FeedForward import FeedForward
from kairots.limits import Range, check
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
)


class FeDaL(Model):
    GROUP = "Transformer > Patch tokens"
    TASKS = ("Forecasting", "MaskedPatches")

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """`d_model` is the token width and `d_ff` the width inside the feed-forward block (Vaswani et al., 2017)."""

        name: str = "FeDaL"
        head: str = "Imputation"
        input_length: Annotated[int, Range(low=1)] = 1024
        output_length: Annotated[int, Range(low=1)] = 96
        input_channels: Annotated[int, Range(low=1)] = 1
        patch_length: Annotated[int, Range(low=1)] = 32
        stride: Annotated[int, Range(low=1)] = 32
        d_model: Annotated[int, Range(low=1)] = 512
        d_ff: Annotated[int, Range(low=1)] = 512
        encoder_layers: Annotated[int, Range(low=1)] = 4
        attention_heads: Annotated[int, Range(low=1)] = 4
        dropout: float = 0.1
        causal: bool = True
        position: Literal["learned", "rotary"] = "learned"
        norm: Literal["layer", "batch"] = "layer"

        def __post_init__(self) -> None:
            check(self)
            if self.patch_length > self.input_length:
                raise ValueError("FeDaL patch_length exceeds input_length")
            width, rest = divmod(self.d_model, self.attention_heads)
            if rest or (self.position == "rotary" and width % 2):
                raise ValueError(
                    "FeDaL d_model must divide by attention_heads, into an even width "
                    "for rotary positions"
                )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: FeDaL.Config = config
        self.patches = (config.input_length - config.patch_length) // config.stride + 1
        self.embedding = nn.Linear(config.patch_length, config.d_model, bias=False)
        self.position = (
            nn.Parameter(
                torch.empty(self.patches, config.d_model).uniform_(-0.02, 0.02)
            )
            if config.position == "learned"
            else None
        )
        self.dropout = nn.Dropout(config.dropout)
        self.encoder = nn.ModuleList(
            _Layer(config=config) for _ in range(config.encoder_layers)
        )
        self.norm = (
            nn.LayerNorm(config.d_model)
            if config.norm == "layer"
            else nn.BatchNorm1d(config.d_model)
        )
        self.head_dropout = nn.Dropout(config.dropout)
        if config.head == "Imputation":
            self.reconstruction = nn.Linear(config.d_model, config.patch_length)
        else:
            self.head = nn.Linear(self.patches * config.d_model, config.output_length)

    def latent(self, *, patches: Tensor) -> Tensor:
        """[batch, channels, N, P] to the tokens [batch, channels, N, D]."""
        batch, channels = patches.shape[:2]
        tokens = self.embedding(patches.flatten(0, 1))
        if self.position is not None:
            tokens = tokens + self.position
        tokens = self.dropout(tokens)
        for layer in self.encoder:
            tokens = layer(tokens)
        if self.config.norm == "batch":
            tokens = self.norm(tokens.transpose(1, 2)).transpose(1, 2)
        else:
            tokens = self.norm(tokens)
        return tokens.unflatten(0, (batch, channels))

    def split(self, *, batch_x: Tensor) -> Tensor:
        """The patches of `MaskedPatches`, laid end to end in time, as [batch, channels, N, P]."""
        batch, _, channels = batch_x.shape
        return batch_x.transpose(1, 2).reshape(batch, channels, self.patches, -1)

    def reconstruct(self, *, tokens: Tensor) -> Tensor:
        """Tokens to the patches laid end to end in time, [batch, N P, channels]."""
        output = self.reconstruction(self.head_dropout(tokens))
        return output.flatten(2).transpose(1, 2)

    def imputation(self, *, batch_x: Tensor) -> Tensor:
        return self.reconstruct(tokens=self.latent(patches=self.split(batch_x=batch_x)))

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        used = config.patch_length + config.stride * (self.patches - 1)
        series = batch_x.transpose(1, 2)[..., -used:]
        tokens = self.latent(
            patches=series.unfold(-1, config.patch_length, config.stride)
        )
        return self.head(self.head_dropout(tokens.flatten(2))).transpose(1, 2)


class _Layer(nn.Module):
    """Self-attention and a feed-forward block, each followed by a residual sum and LayerNorm."""

    def __init__(self, *, config: FeDaL.Config) -> None:
        super().__init__()
        self.config = config
        width = config.d_model
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.attention_norm = nn.LayerNorm(width)
        self.feedforward = FeedForward(
            d_model=width, d_ff=config.d_ff, dropout=config.dropout, activation="gelu"
        )
        self.feedforward_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, tokens: Tensor) -> Tensor:  # positional: nn.Module call.
        heads = self.config.attention_heads
        query, key, value = (
            project(tokens).unflatten(-1, (heads, -1)).transpose(1, 2)
            for project in (self.query, self.key, self.value)
        )
        if self.config.position == "rotary":
            query, key = rotate(features=query), rotate(features=key)
        context = functional.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.config.dropout if self.training else 0.0,
            is_causal=self.config.causal,
        )
        context = self.output(context.transpose(1, 2).flatten(2))
        tokens = self.attention_norm(tokens + self.dropout(context))
        return self.feedforward_norm(tokens + self.feedforward(tokens))


def rotate(*, features: Tensor) -> Tensor:
    """Rotary positions (Su et al., 2021) on [..., steps, width], the halves of the width paired."""
    steps, width = features.shape[-2:]
    rates = 1.0 / 10000 ** (torch.arange(0, width, 2, device=features.device) / width)
    angles = torch.outer(torch.arange(steps, device=features.device), rates)
    angles = angles.to(features.dtype).repeat(1, 2)
    first, last = features.chunk(2, dim=-1)
    turned = torch.cat([-last, first], dim=-1)
    return features * angles.cos() + turned * angles.sin()
