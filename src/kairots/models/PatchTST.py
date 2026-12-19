"""Encode patches of each series with a channel-independent transformer.

Title: A Time Series is Worth 64 Words: Long-term Forecasting with Transformers
Authors: Nie et al.
Venue: International Conference on Learning Representations, 2023
DOI: none
Preprint: arXiv:2211.14730v2
Code: https://github.com/yuqinie98/PatchTST/tree/204c21efe0b39603ad6e2ca640ef5896646ab1a9
ID: 242
Family: Model > Transformer
Tasks: Forecasting
OpenReview: https://openreview.net/forum?id=Jbdc0vTOcol
Time complexity: L^2
Memory complexity: L^2
Test steps: 1

Its `PatchTST_supervised` (models/PatchTST.py, layers/PatchTST_backbone.py) and `PatchTST_self_supervised` (src/models/patchTST.py) are both covered.
The paper is published, so the defaults follow it; the official code fills the options the paper does not name.

Every channel passes through one shared backbone on its own (channel-independence):

- RevIN per window and channel (`revin`), with the optional affine and subtract-last of the official layer.
- Patches of `patch_length` with `stride`; `padding_patch: "end"` first repeats the last value `stride` times (the paper's N = floor((L-P)/S) + 2).
  `"none"` drops the steps after the last whole patch, `"trim_start"` those before the first (the self-supervised code).
- A linear patch projection, shared or one per channel (`shared_projection`).
  The positional encoding `positional` is added (learnable `zeros` by default; see `_positional`), then dropout.
- `encoder_layers` layers of multi-head self-attention with residual attention scores, BatchNorm (or LayerNorm) and a GELU feed-forward.
  `pre_norm` moves the norms before each sublayer.
- A flatten head to `output_length`, shared across channels or one per channel (`individual`).
  `dropout_before_head` applies the shared head's dropout before its linear layer, as the self-supervised code does.

`decomposition` splits the input by a `kernel_size` moving average into trend and residual, each with its own backbone, and sums the forecasts.
The paper's ablations are config values: `patch_length: 1, stride: 1` (no patching) and `revin: false` (-IN).

Self-supervised pre-training (paper Sec. 3.2) is the `MaskedPatches` task, whose input is already normalized, patched and masked.
With that task the model skips RevIN and patching and reconstructs every patch with a dropout and a D x P linear head (`reconstruction`).
Linear probing and fine-tuning are Forecasting runs started from it by the `Pretrained` initializer, with a new head.
The official self-supervised settings are `padding_patch: "trim_start"` and `stride` equal to `patch_length`.
They also set `residual_attention: false`, `activation: "relu"` and `dropout_before_head: true`.
"""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.RevIN import RevIN
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
    Sliceable,
)

POSITIONAL = (
    "none",
    "zero",
    "zeros",
    "normal",
    "uniform",
    "lin1d",
    "exp1d",
    "lin2d",
    "exp2d",
    "sincos",
)


class PatchTST(Model, Sliceable):
    GROUP = "Transformer"
    TASKS = ("Forecasting", "MaskedPatches")

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model/d_ff; PatchTST: patch length and stride."""

        name: str = "PatchTST"
        head: str = "Forecasting"
        input_length: int = 336
        output_length: int = 96
        input_channels: int = 7
        patch_length: int = 16
        stride: int = 8
        padding_patch: Literal["end", "none", "trim_start"] = "end"
        shared_projection: bool = True
        d_model: int = 128
        d_ff: int = 256
        encoder_layers: int = 3
        attention_heads: int = 16
        dropout: float = 0.2
        attention_dropout: float = 0.0
        head_dropout: float = 0.0
        norm: Literal["batch", "layer"] = "batch"
        pre_norm: bool = False
        residual_attention: bool = True
        activation: Literal["gelu", "relu"] = "gelu"
        positional: str = "zeros"
        learn_positional: bool = True
        revin: bool = True
        affine: bool = False
        subtract_last: bool = False
        decomposition: bool = False
        kernel_size: int = 25
        individual: bool = False
        dropout_before_head: bool = False

        def __post_init__(self) -> None:
            if (
                min(
                    self.input_length,
                    self.output_length,
                    self.input_channels,
                    self.patch_length,
                    self.stride,
                    self.d_model,
                    self.d_ff,
                    self.encoder_layers,
                    self.attention_heads,
                )
                < 1
            ):
                raise ValueError("PatchTST sizes must be positive")
            if self.patch_length > self.input_length:
                raise ValueError("PatchTST patch_length exceeds input_length")
            if self.d_model % self.attention_heads:
                raise ValueError("PatchTST d_model must divide by attention_heads")
            if self.positional not in POSITIONAL:
                raise ValueError(f"PatchTST positional must be one of {POSITIONAL}")
            if self.padding_patch not in ("end", "none", "trim_start"):
                raise ValueError("PatchTST padding_patch is end, none or trim_start")
            if self.head == "Imputation" and (
                self.decomposition or self.padding_patch == "end"
            ):
                raise ValueError(
                    "PatchTST pre-training has no decomposition or end padding"
                )
            if self.norm not in ("batch", "layer"):
                raise ValueError("PatchTST norm is batch or layer")
            if self.decomposition and self.kernel_size % 2 == 0:
                raise ValueError("PatchTST kernel_size must be odd")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        if config.decomposition:
            self.trend = _Backbone(config=config)
            self.residual = _Backbone(config=config)
        else:
            self.backbone = _Backbone(config=config)

    def imputation(self, *, batch_x: Tensor) -> Tensor:
        """Reconstruct the patches of `MaskedPatches`: [batch, N P, C] to the same shape."""
        backbone = self.backbone
        batch, length, channels = batch_x.shape
        patches = batch_x.reshape(batch, backbone.patches, -1, channels).permute(
            0, 3, 1, 2
        )
        tokens = backbone.encode(patches)  # [batch, C, N, D]
        output = backbone.reconstruction(
            backbone.head_dropout(tokens)
        )  # [batch, C, N, P]
        return output.permute(0, 2, 3, 1).reshape(batch, length, channels)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        if not self.config.decomposition:
            return self.backbone(batch_x)
        half = (self.config.kernel_size - 1) // 2
        padded = torch.cat(
            [
                batch_x[:, :1].expand(-1, half, -1),
                batch_x,
                batch_x[:, -1:].expand(-1, half, -1),
            ],
            dim=1,
        )
        trend = functional.avg_pool1d(
            padded.transpose(1, 2), kernel_size=self.config.kernel_size, stride=1
        ).transpose(1, 2)
        return self.residual(batch_x - trend) + self.trend(trend)


class _Backbone(nn.Module):
    """RevIN, patching, channel-independent encoder and flatten head: [batch, L, C] to [batch, T, C]."""

    def __init__(self, *, config: PatchTST.Config) -> None:
        super().__init__()
        self.config = config
        self.revin = (
            RevIN(
                input_channels=config.input_channels,
                affine=config.affine,
                detach_scale=True,
                subtract_last=config.subtract_last,
            )
            if config.revin
            else None
        )
        patches = (config.input_length - config.patch_length) // config.stride + 1
        patches += config.padding_patch == "end"
        self.patches = patches
        self.encoder_embedding = _PatchEmbedding(config=config, patches=patches)
        self.dropout = nn.Dropout(config.dropout)
        self.encoder = nn.ModuleList(
            _EncoderLayer(config=config) for _ in range(config.encoder_layers)
        )
        self.head_dropout = nn.Dropout(config.head_dropout)
        if config.head == "Imputation":
            self.reconstruction = nn.Linear(config.d_model, config.patch_length)
            return
        width = config.d_model * patches
        heads = config.input_channels if config.individual else 1
        self.head = nn.ModuleList(
            nn.Linear(width, config.output_length) for _ in range(heads)
        )
        for linear in self.head:
            # Reads [d_model, patches] flattened, d_model-major (see the naming rule).
            setattr(linear, "width_major", True)

    def forward(self, batch_x: Tensor) -> Tensor:  # positional: nn.Module call.
        config = self.config
        if self.revin is not None:
            batch_x = self.revin(features=batch_x, mode="norm")
        series = batch_x.transpose(1, 2)  # [batch, channels, L]
        if config.padding_patch == "end":
            series = torch.cat(
                [series, series[..., -1:].expand(-1, -1, config.stride)], dim=-1
            )
        elif config.padding_patch == "trim_start":
            used = config.patch_length + config.stride * (self.patches - 1)
            series = series[..., series.shape[-1] - used :]
        patches = series.unfold(-1, config.patch_length, config.stride)
        # Flatten [d_model, patches] per channel, as the official head does.
        flat = self.encode(patches).transpose(2, 3).flatten(2)
        if len(self.head) == 1 and config.dropout_before_head:
            output = self.head[0](self.head_dropout(flat))
        elif len(self.head) == 1:
            output = self.head_dropout(self.head[0](flat))
        else:
            # One dropout call per channel, in the official order.
            output = torch.stack(
                [
                    self.head_dropout(head(flat[:, index]))
                    for index, head in enumerate(self.head)
                ],
                dim=1,
            )
        output = output.transpose(1, 2)
        if self.revin is not None:
            output = self.revin(features=output, mode="denorm")
        return output

    def encode(self, patches: Tensor) -> Tensor:  # positional: one tensor in, one out.
        """Patch projection, positions and encoder layers: [batch, C, N, P] to [batch, C, N, D]."""
        batch, channels = patches.shape[:2]
        embedding = self.encoder_embedding
        if isinstance(embedding.value, nn.ModuleList):
            tokens = torch.stack(
                [
                    projection(patches[:, index])
                    for index, projection in enumerate(embedding.value)
                ],
                dim=1,
            )
        else:
            tokens = embedding.value(patches)
        tokens = self.dropout(
            tokens.reshape(batch * channels, self.patches, -1) + embedding.position
        )
        scores = None
        for layer in self.encoder:
            tokens, scores = layer(tokens, scores)
        return tokens.reshape(batch, channels, self.patches, -1)


class _EncoderLayer(nn.Module):
    """Official TSTEncoderLayer: residual-score attention and a feed-forward, each with residual dropout and BatchNorm."""

    def __init__(self, *, config: PatchTST.Config) -> None:
        super().__init__()
        self.config = config
        width = config.d_model
        self.heads = config.attention_heads
        self.attention = _Attention(width=width)
        self.output_dropout = nn.Dropout(config.dropout)
        self.attention_dropout = nn.Dropout(config.attention_dropout)
        self.scale = (width // self.heads) ** -0.5
        self.dropout_attention = nn.Dropout(config.dropout)
        self.attention_norm = _norm(config=config)
        self.feedforward = _FeedForward(config=config)
        self.dropout_feedforward = nn.Dropout(config.dropout)
        self.feedforward_norm = _norm(config=config)

    def forward(  # positional: nn.Module call.
        self, tokens: Tensor, previous: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        config = self.config
        if config.pre_norm:
            tokens = self.attention_norm(tokens)
        rows, length, width = tokens.shape
        split = (rows, length, self.heads, width // self.heads)
        query = self.attention.query(tokens).view(split).transpose(1, 2)
        key = self.attention.key(tokens).view(split).transpose(1, 2)
        value = self.attention.value(tokens).view(split).transpose(1, 2)
        scores = query @ key.transpose(-1, -2) * self.scale
        if config.residual_attention and previous is not None:
            scores = scores + previous
        weights = self.attention_dropout(torch.softmax(scores, dim=-1))
        attended = (weights @ value).transpose(1, 2).reshape(rows, length, width)
        tokens = tokens + self.dropout_attention(
            self.output_dropout(self.attention.output(attended))
        )
        if not config.pre_norm:
            tokens = self.attention_norm(tokens)
        if config.pre_norm:
            tokens = self.feedforward_norm(tokens)
        tokens = tokens + self.dropout_feedforward(self.feedforward(tokens))
        if not config.pre_norm:
            tokens = self.feedforward_norm(tokens)
        return tokens, scores if config.residual_attention else None


class _PatchEmbedding(nn.Module):
    """Patch projection (`value`, shared or one per channel) and the positional encoding (`position`)."""

    def __init__(self, *, config: PatchTST.Config, patches: int) -> None:
        super().__init__()
        self.value = (
            nn.Linear(config.patch_length, config.d_model)
            if config.shared_projection
            else nn.ModuleList(
                nn.Linear(config.patch_length, config.d_model)
                for _ in range(config.input_channels)
            )
        )
        self.position = _positional(config=config, patches=patches)


class _Attention(nn.Module):
    """Query, key, value and output projections; the encoder layer computes the residual-score attention."""

    def __init__(self, *, width: int) -> None:
        super().__init__()
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)


class _FeedForward(nn.Module):
    """d_model -> d_ff (`expand`), activation, dropout, d_ff -> d_model (`contract`)."""

    def __init__(self, *, config: PatchTST.Config) -> None:
        super().__init__()
        self.expand = nn.Linear(config.d_model, config.d_ff)
        self.activation = nn.GELU() if config.activation == "gelu" else nn.ReLU()
        self.dropout = nn.Dropout(config.dropout)
        self.contract = nn.Linear(config.d_ff, config.d_model)

    def forward(self, features: Tensor) -> Tensor:  # positional: nn.Module call.
        return self.contract(self.dropout(self.activation(self.expand(features))))


class _BatchNorm(nn.Module):
    """BatchNorm over d_model for [rows, tokens, d_model] (the official Transpose, BatchNorm1d, Transpose)."""

    def __init__(self, *, width: int) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(width)

    def forward(self, tokens: Tensor) -> Tensor:  # positional: nn.Module call.
        return self.norm(tokens.transpose(1, 2)).transpose(1, 2)


def _norm(*, config: PatchTST.Config) -> nn.Module:
    if config.norm == "batch":
        return _BatchNorm(width=config.d_model)
    return nn.LayerNorm(config.d_model)


def _normalized(*, values: Tensor) -> Tensor:
    values = values - values.mean()
    return values / (values.std() * 10)


def _positional(*, config: PatchTST.Config, patches: int) -> nn.Parameter:
    """Official `positional_encoding`: the encoding [patches, d_model or 1] and whether it learns."""
    kind, width = config.positional, config.d_model
    learn = config.learn_positional and kind != "none"
    grid = torch.linspace(0, 1, patches).reshape(-1, 1)
    if kind in ("none", "zeros"):
        values = torch.empty(patches, width).uniform_(-0.02, 0.02)
    elif kind == "zero":
        values = torch.empty(patches, 1).uniform_(-0.02, 0.02)
    elif kind == "normal":
        values = torch.zeros(patches, 1).normal_(mean=0.0, std=0.1)
    elif kind == "uniform":
        values = torch.zeros(patches, 1).uniform_(0.0, 0.1)
    elif kind in ("lin1d", "exp1d"):
        values = _normalized(values=2 * grid ** (0.5 if kind == "exp1d" else 1) - 1)
    elif kind in ("lin2d", "exp2d"):
        exponent = 0.5 if kind == "exp2d" else 1.0
        columns = torch.linspace(0, 1, width).reshape(1, -1)
        values = 2 * (grid**exponent) * (columns**exponent) - 1
        # The official search moves the exponent until the mean is within 1e-3 of zero.
        for _ in range(99):
            if abs(values.mean()) <= 1e-3:
                break
            exponent += 0.001 if values.mean() > 1e-3 else -0.001
            values = 2 * (grid**exponent) * (columns**exponent) - 1
        values = _normalized(values=values)
    else:
        position = torch.arange(patches).unsqueeze(1)
        rate = torch.exp(torch.arange(0, width, 2) * -(math.log(10000.0) / width))
        values = torch.zeros(patches, width)
        values[:, 0::2] = torch.sin(position * rate)
        values[:, 1::2] = torch.cos(position * rate)
        values = _normalized(values=values)
    return nn.Parameter(values, requires_grad=learn)
