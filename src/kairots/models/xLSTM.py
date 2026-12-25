"""Forecast or classify time series with a stack of mLSTM and sLSTM xLSTM blocks.

Title: xLSTM: Extended Long Short-Term Memory
Authors: Beck et al.
Venue: Conference on Neural Information Processing Systems, 2024
DOI: none
Preprint: arXiv:2405.04517v2
Code: https://github.com/NX-AI/xlstm/tree/b6ef486effc85e8160604a499c004abbd225b824
ID: none
Family: Model > Recurrent > xLSTM
Tasks: Forecasting, Classification

The paper's sLSTM has exponential input and forget gates, a scalar cell memory, a normalizer state and a stabilizer state.
It has memory mixing between head positions (paper Sec. 3.1).
Its mLSTM has a matrix memory cell updated by a covariance rule, exponential gates and a stabilizer state (paper Sec. 3.2).
The blocks live in `layers/xLSTMBlock.py`, `layers/sLSTM.py` and `layers/mLSTM.py`, evaluated by `kernels/slstm` and `kernels/mlstm`.
The stack uses the paper's residually stacked pre-LayerNorm blocks.
An sLSTM block has its post up-projection feedforward after the recurrent layer.
An mLSTM block has its pre up-projection inside the mLSTM layer (paper Sec. 4 and Fig. 3).

The official default configuration adds mechanisms the paper leaves to the implementation.
Official code: `xlstm_block_stack.py`, `blocks/xlstm_block.py`, `blocks/mlstm/layer.py` and `blocks/slstm/layer.py` at NX-AI/xlstm@b6ef486e.
Official code: `components/feedforward.py`, `components/conv.py` and `components/linear_headwise.py` at NX-AI/xlstm@b6ef486e.
It uses a depthwise causal convolution with SiLU on the sLSTM input and forget gates and on the mLSTM branch.
It uses headwise q/k/v projections with block size 4.
It rounds the inner width up to a multiple of 64 from `proj_factor` 2.
It uses a gated GELU feedforward on sLSTM blocks, rounded up to a multiple of 64 from `proj_factor` 1.3.
It uses multi-head layer normalization, group normalization and dropout.
The stack's `dropout` and `bias` reach the recurrent layers, not the feedforward.
It uses the power-law forget bias over head positions and depth.
It uses small and Wang weight initializations.
Its defaults are width 128, four heads, one mLSTM block, a post-blocks LayerNorm and no linear biases.

Neither the paper nor the official code settles time-series inputs and outputs.
This model adds a per-step linear embedding from `input_channels` to `d_model`.
For forecasting it flattens `[input_length, d_model]` and applies a linear projection.
For classification it applies GELU, dropout, flatten and a linear projection.
It adds no instance normalization, positional encoding, patching or decomposition.
"""

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Annotated, Any

from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.xLSTMBlock import d_model_axis, xLSTMBlock, xLSTMLayerNorm
from kairots.limits import Range, check
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
    Sliceable,
)


class xLSTM(Model, Sliceable):
    GROUP = "Recurrent > xLSTM"
    TASKS = ("Forecasting", "Classification")

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model/d_ff; Beck et al.: xLSTM block stack, with the official defaults."""

        name: str = "xLSTM"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 96
        output_length: int = 24
        input_channels: Annotated[int, Range(low=1)] = 7
        output_channels: int = 7
        d_model: Annotated[int, Range(low=1)] = 128
        d_ff: Annotated[int, Range(low=1)] = 192
        encoder_layers: Annotated[int, Range(low=1)] = 1
        heads: Annotated[int, Range(low=1)] = 4
        slstm_at: tuple[int, ...] = ()
        conv1d_kernel_size: Annotated[int, Range(low=0)] = 4
        qkv_proj_blocksize: Annotated[int, Range(low=1)] = 4
        proj_factor: Annotated[float, Range(low=0.0, low_open=True)] = 2.0
        dropout: Annotated[float, Range(low=0.0, high=1.0, high_open=True)] = 0.0
        bias: bool = False
        add_post_blocks_norm: bool = True
        num_classes: int = 2

        def __post_init__(self) -> None:
            check(self)
            if self.d_model % self.heads:
                raise ValueError("xLSTM d_model must divide by heads")
            inner_width = math.ceil(self.proj_factor * self.d_model / 64) * 64
            if inner_width % self.qkv_proj_blocksize:
                raise ValueError("xLSTM qkv_proj_blocksize must divide the inner width")
            if inner_width % self.heads:
                raise ValueError("xLSTM inner width must divide by heads")
            if any(not 0 <= index < self.encoder_layers for index in self.slstm_at):
                raise ValueError(
                    "xLSTM slstm_at entries must lie in [0, encoder_layers)"
                )
            if self.head == "Forecasting":
                if min(self.output_length, self.output_channels) < 1:
                    raise ValueError(
                        "xLSTM forecasting output length and channels must be positive"
                    )
                if self.output_channels > self.input_channels:
                    raise ValueError(
                        "xLSTM output_channels cannot exceed input_channels"
                    )
            elif min(self.output_length, self.output_channels) < 0:
                raise ValueError("xLSTM output length and channels must be nonnegative")
            if self.head == "Classification" and self.num_classes < 2:
                raise ValueError("xLSTM classification needs at least 2 classes")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: xLSTM.Config = config
        self.encoder_embedding = nn.Sequential(
            OrderedDict(
                value=nn.Linear(config.input_channels, config.d_model, bias=config.bias)
            )
        )
        self.encoder = nn.ModuleList(
            xLSTMBlock(
                cell="sLSTM" if index in config.slstm_at else "mLSTM",
                d_model=config.d_model,
                d_ff=config.d_ff,
                heads=config.heads,
                conv1d_kernel_size=config.conv1d_kernel_size,
                dropout=config.dropout,
                block_index=index,
                block_count=config.encoder_layers,
                bias=config.bias,
                qkv_proj_blocksize=config.qkv_proj_blocksize,
                proj_factor=config.proj_factor,
            )
            for index in range(config.encoder_layers)
        )
        self.encoder_norm: nn.Module = (
            xLSTMLayerNorm(width=config.d_model)
            if config.add_post_blocks_norm
            else nn.Identity()
        )
        self.head: nn.Module = _HEADS[config.head](config=config)

    def _encode(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        if batch_x.ndim != 3 or tuple(batch_x.shape[1:]) != (
            config.input_length,
            config.input_channels,
        ):
            raise ValueError(
                f"xLSTM expects [batch, {config.input_length}, {config.input_channels}]"
            )
        features = self.encoder_embedding(batch_x)
        for block in self.encoder:
            features = block(features=features)
        return self.encoder_norm(features)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return self.head(features=self._encode(batch_x=batch_x))

    # Both tasks encode the window and then run their own head.
    classification = forecasting

    def width_layout(self, *, name: str) -> dict[int, tuple[int, int, str, int]]:
        """{axis: (outer, inner, field, width)} of parameter `name`: the widths each axis reads or writes."""
        config = self.config
        heads = config.heads
        head_width = config.d_model // heads
        parts = name.split(".")
        if parts[0] in ("encoder_embedding", "encoder_norm"):
            return d_model_axis(axis=0, heads=heads, head_width=head_width)
        if parts[0] == "head":
            if parts[1] == "projection" and parts[-1] == "weight":
                return {
                    1: (
                        config.input_length * heads,
                        1,
                        "d_model",
                        head_width,
                    )
                }
            return {}
        if parts[0] != "encoder":
            return {}
        block: Any = self.encoder[int(parts[1])]
        return block.width_layout(parts=parts[2:])


class _Forecasting(nn.Module):
    """Flatten the encoded window and project to `[output_length, output_channels]`."""

    def __init__(self, *, config: xLSTM.Config) -> None:
        super().__init__()
        self.output_length = config.output_length
        self.output_channels = config.output_channels
        self.projection = nn.Linear(
            config.input_length * config.d_model,
            config.output_length * config.output_channels,
        )

    def forward(self, *, features: Tensor) -> Tensor:
        return self.projection(features.flatten(1)).view(
            features.shape[0], self.output_length, self.output_channels
        )


class _Classification(nn.Module):
    """GELU, dropout, flatten and linear projection to class logits."""

    def __init__(self, *, config: xLSTM.Config) -> None:
        super().__init__()
        self.dropout = nn.Dropout(config.dropout)
        self.projection = nn.Linear(
            config.input_length * config.d_model, config.num_classes
        )

    def forward(self, *, features: Tensor) -> Tensor:
        return self.projection(self.dropout(functional.gelu(features)).flatten(1))


_HEADS = {"Forecasting": _Forecasting, "Classification": _Classification}
