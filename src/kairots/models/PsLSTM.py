"""Forecast each channel from its patches with a shared stack of sLSTM blocks.

Title: Unlocking the Power of LSTM for Long Term Time Series Forecasting
Authors: Kong et al.
Venue: AAAI Conference on Artificial Intelligence, 2025
DOI: 10.1609/aaai.v39i11.33303
Preprint: arXiv:2408.10006
Code: https://github.com/Eleanorkong/P-sLSTM/tree/c22933c3c6e3d810b38ca0fe558a6c3b76b7d348
ID: 3515
Family: Model > Recurrent > xLSTM
Tasks: Forecasting

Every channel passes through one shared backbone on its own (paper Sec. Overall Structure and Fig. 1):

- The window is cut into patches of `patch_length` with `stride` and no padding (official `models/P_sLSTM.py`).
  This gives N = floor((L - P) / S) + 1 patches, and steps after the last whole patch are dropped.
- One linear layer embeds each patch into `d_model`.
  There is no positional encoding and no instance normalization.
- `encoder_layers` residual sLSTM blocks read the N patches in order, then a LayerNorm.
  Each block has a gated GELU feed-forward of width `d_ff`, the official 1.3 * `d_model` rounded up to a multiple of 64.
- The N encoded patches are flattened and one linear layer maps them to `output_length`.

The official scripts pass a dropout of 0.1 that the released model never reads, so `dropout` defaults to 0.
The paper's variants without memory mixing (Table 3) and with channel mixing (Table 4) have no released code and are not included.
"""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Annotated, Any

from torch import Tensor, nn

from kairots.layers.xLSTMBlock import d_model_axis, xLSTMBlock, xLSTMLayerNorm
from kairots.limits import Range, check
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
    Sliceable,
)


class PsLSTM(Model, Sliceable):
    GROUP = "Recurrent > xLSTM"

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model patch embedding width and d_ff feed-forward width."""

        name: str = "PsLSTM"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 336
        output_length: Annotated[int, Range(low=1)] = 96
        input_channels: Annotated[int, Range(low=1)] = 7
        patch_length: Annotated[int, Range(low=1)] = 6
        stride: Annotated[int, Range(low=1)] = 6
        d_model: Annotated[int, Range(low=1)] = 100
        d_ff: Annotated[int, Range(low=1)] = 192
        encoder_layers: Annotated[int, Range(low=1)] = 1
        heads: Annotated[int, Range(low=1)] = 4
        conv1d_kernel_size: Annotated[int, Range(low=0)] = 4
        dropout: Annotated[float, Range(low=0.0, high=1.0, high_open=True)] = 0.0

        def __post_init__(self) -> None:
            check(self)
            if self.d_model % self.heads:
                raise ValueError("PsLSTM d_model must divide by heads")
            if self.patch_length > self.input_length:
                raise ValueError("PsLSTM patch_length cannot exceed input_length")

        @property
        def patches(self) -> int:
            return (self.input_length - self.patch_length) // self.stride + 1

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: PsLSTM.Config = config
        self.encoder_embedding = nn.Sequential(
            OrderedDict(value=nn.Linear(config.patch_length, config.d_model))
        )
        self.encoder = nn.ModuleList(
            xLSTMBlock(
                cell="sLSTM",
                d_model=config.d_model,
                d_ff=config.d_ff,
                heads=config.heads,
                conv1d_kernel_size=config.conv1d_kernel_size,
                dropout=config.dropout,
                block_index=index,
                block_count=config.encoder_layers,
            )
            for index in range(config.encoder_layers)
        )
        self.encoder_norm = xLSTMLayerNorm(width=config.d_model)
        self.head = nn.Linear(config.patches * config.d_model, config.output_length)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        if batch_x.ndim != 3 or tuple(batch_x.shape[1:]) != (
            config.input_length,
            config.input_channels,
        ):
            raise ValueError(
                f"PsLSTM expects [batch, {config.input_length}, {config.input_channels}]"
            )
        series = batch_x.transpose(1, 2).flatten(0, 1)
        patches = series.unfold(-1, config.patch_length, config.stride)
        features = self.encoder_embedding(patches)
        for block in self.encoder:
            features = block(features=features)
        forecast = self.head(self.encoder_norm(features).flatten(1))
        return forecast.unflatten(0, (-1, config.input_channels)).transpose(1, 2)

    def width_layout(self, *, name: str) -> dict[int, tuple[int, int, str, int]]:
        """{axis: (outer, inner, field, width)} of parameter `name`: the widths each axis reads or writes."""
        config = self.config
        head_width = config.d_model // config.heads
        parts = name.split(".")
        if parts[0] in ("encoder_embedding", "encoder_norm"):
            return d_model_axis(axis=0, heads=config.heads, head_width=head_width)
        if parts[0] == "head":
            if parts[-1] == "bias":
                return {}
            return {1: (config.patches * config.heads, 1, "d_model", head_width)}
        block: Any = self.encoder[int(parts[1])]
        return block.width_layout(parts=parts[2:])
