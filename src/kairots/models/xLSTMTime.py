"""Decompose the window, map both parts to the horizon, and refine the sum with xLSTM blocks over the variates.

Title: xLSTMTime: Long-Term Time Series Forecasting with xLSTM
Authors: Alharthi and Mahmood
Venue: AI, 2024
DOI: 10.3390/ai5030071
Preprint: arXiv:2407.10240v3
Code: https://github.com/muslehal/xLSTMTime/tree/db43526e006029586071fa0b8850f00b83e76622
ID: 482
Family: Model > Recurrent > xLSTM, Model > Linear > Trained
Tasks: Forecasting

The steps follow the paper's Sec. 3 and take from the official `xlstm.py` what the paper leaves open:

- RevIN per window and variate without learnable values, undone on the forecast.
- A moving average of 25 steps with replicated edges gives the trend, and the rest is the seasonal part.
  The paper's text calls the average learnable, but its Eq. 20 and the official code use this fixed one.
- One linear map from `input_length` to `output_length` per part, started at 1 / `input_length`, then their sum.
- A linear map from `output_length` to `d_model`, one token per variate.
- `batch_norm` normalizes each variate over the batch and the token width, as the paper describes.
  The official code creates this layer and leaves its call commented out.
- `encoder_layers` xLSTM blocks that read the variates in order, then a LayerNorm.
  `cell` is "sLSTM" for the paper's small datasets (ETT, ILI, Weather) and "mLSTM" for Electricity, Traffic and PEMS.
  The official code always builds sLSTM blocks.
- One linear map from `d_model` to `output_length`, shared by all variates.

The official validation loader returns the test split, so its best checkpoint is chosen on test data.
KairoTS chooses it on the validation split, and its results can therefore be worse than the published ones.
"""

from dataclasses import dataclass
from typing import Annotated, Any, Literal

from torch import Tensor, nn

from kairots.layers.RevIN import RevIN
from kairots.layers.SeriesDecomposition import decompose
from kairots.layers.TemporalLinear import TemporalLinear
from kairots.layers.xLSTMBlock import d_model_axis, xLSTMBlock, xLSTMLayerNorm
from kairots.limits import Range, check
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
    Sliceable,
)


class xLSTMTime(Model, Sliceable):
    GROUP = ("Recurrent > xLSTM", "Linear > Trained")

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model variate token width and d_ff feed-forward width of the sLSTM blocks."""

        name: str = "xLSTMTime"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 512
        output_length: Annotated[int, Range(low=1)] = 96
        input_channels: Annotated[int, Range(low=1)] = 7
        d_model: Annotated[int, Range(low=1)] = 256
        d_ff: Annotated[int, Range(low=1)] = 384
        encoder_layers: Annotated[int, Range(low=1)] = 3
        heads: Annotated[int, Range(low=1)] = 4
        conv1d_kernel_size: Annotated[int, Range(low=0)] = 4
        dropout: Annotated[float, Range(low=0.0, high=1.0, high_open=True)] = 0.0
        cell: Literal["sLSTM", "mLSTM"] = "sLSTM"
        batch_norm: bool = True

        def __post_init__(self) -> None:
            check(self)
            if self.d_model % self.heads:
                raise ValueError("xLSTMTime d_model must divide by heads")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: xLSTMTime.Config = config
        channels = config.input_channels
        self.revin = RevIN(input_channels=channels, detach_scale=True)
        self.temporal = nn.ModuleDict(
            {
                part: TemporalLinear(
                    input_length=config.input_length,
                    output_length=config.output_length,
                    input_channels=channels,
                    individual=False,
                )
                for part in ("seasonal", "trend")
            }
        )
        for name, weight in self.temporal.named_parameters():
            if name.endswith("weight"):
                nn.init.constant_(weight, 1 / config.input_length)
        self.encoder_embedding = nn.Linear(config.output_length, config.d_model)
        self.batch_norm = nn.BatchNorm1d(channels) if config.batch_norm else None
        self.encoder = nn.ModuleList(
            xLSTMBlock(
                cell=config.cell,
                d_model=config.d_model,
                d_ff=config.d_ff,
                heads=config.heads,
                conv1d_kernel_size=config.conv1d_kernel_size,
                dropout=config.dropout,
                block_index=index,
                block_count=config.encoder_layers,
                bias=True,
            )
            for index in range(config.encoder_layers)
        )
        self.encoder_norm = xLSTMLayerNorm(width=config.d_model)
        self.head = nn.Linear(config.d_model, config.output_length)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        if batch_x.ndim != 3 or tuple(batch_x.shape[1:]) != (
            config.input_length,
            config.input_channels,
        ):
            raise ValueError(
                f"xLSTMTime expects [batch, {config.input_length}, {config.input_channels}]"
            )
        features = self.revin(features=batch_x, mode="norm")
        seasonal, trend = decompose(features=features, kernel=25)
        forecast = self.temporal["seasonal"](batch_x=seasonal)
        forecast = forecast + self.temporal["trend"](batch_x=trend)
        tokens = self.encoder_embedding(forecast.transpose(1, 2))
        if self.batch_norm is not None:
            tokens = self.batch_norm(tokens)
        for block in self.encoder:
            tokens = block(features=tokens)
        forecast = self.head(self.encoder_norm(tokens)).transpose(1, 2)
        return self.revin(features=forecast, mode="denorm")

    def width_layout(self, *, name: str) -> dict[int, tuple[int, int, str, int]]:
        """{axis: (outer, inner, field, width)} of parameter `name`: the widths each axis reads or writes."""
        config = self.config
        head_width = config.d_model // config.heads
        parts = name.split(".")
        if parts[0] in ("temporal", "batch_norm"):
            return {}
        if parts[0] in ("encoder_embedding", "encoder_norm"):
            return d_model_axis(axis=0, heads=config.heads, head_width=head_width)
        if parts[0] == "head":
            if parts[-1] == "bias":
                return {}
            return d_model_axis(axis=1, heads=config.heads, head_width=head_width)
        block: Any = self.encoder[int(parts[1])]
        return block.width_layout(parts=parts[2:])
