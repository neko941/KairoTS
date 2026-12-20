"""Apply attention across variates and project each variate to its forecast.

Title: iTransformer: Inverted Transformers Are Effective for Time Series Forecasting
Authors: Liu et al.
Venue: International Conference on Learning Representations, 2024
DOI: none
Preprint: arXiv:2310.06625v4
Code: https://github.com/thuml/iTransformer/tree/c2426e68ca13f74aaec08045c5c724d8ad328124
ID: 4791
Family: Layer
Tasks: Forecasting
"""

from dataclasses import dataclass
from typing import Annotated, Literal

from torch import Tensor, nn

from kairots.layers.InvertedEmbedding import InvertedEmbedding
from kairots.layers.InvertedEncoder import InvertedEncoder
from kairots.layers.RevIN import RevIN
from kairots.limits import Range, check
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
    Sliceable,
)


class InvertedTransformer(Model, Sliceable):
    """Implement iTransformer forecasting, with attention hooks for paper variants."""

    TASKS = ("Forecasting",)
    COVARIATES = ("past", "calendar")

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model/d_ff; iTransformer: variate-wise projection."""

        name: str = "iTransformer"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 96
        output_length: Annotated[int, Range(low=0)] = 96
        input_channels: Annotated[int, Range(low=1)] = 7
        output_channels: Annotated[int, Range(low=0)] = 7
        calendar_channels: Annotated[int, Range(low=0)] = 0
        d_model: Annotated[int, Range(low=1)] = 512
        d_ff: Annotated[int, Range(low=1)] = 2048
        encoder_layers: Annotated[int, Range(low=1)] = 2
        attention_heads: Annotated[int, Range(low=1)] = 8
        activation: Literal["gelu", "relu"] = "gelu"
        use_normalization: bool = True

        def __post_init__(self) -> None:
            check(self)
            if (
                self.head == "Forecasting"
                and min(self.output_length, self.output_channels) < 1
            ):
                raise ValueError("iTransformer dimensions and counts must be positive")
            if (
                self.head == "Forecasting"
                and self.output_channels > self.input_channels
            ):
                raise ValueError("iTransformer output_channels exceeds input_channels")
            if self.d_model % self.attention_heads:
                raise ValueError("iTransformer d_model must divide evenly across heads")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.encoder_embedding = InvertedEmbedding(
            input_length=config.input_length,
            d_model=config.d_model,
            dropout=config.dropout,
        )
        self.encoder = nn.ModuleList(
            InvertedEncoder(
                d_model=config.d_model,
                d_ff=config.d_ff,
                attention_heads=config.attention_heads,
                dropout=config.dropout,
                activation=config.activation,
                attention=self._attention(config=config),
            )
            for _ in range(config.encoder_layers)
        )
        self.encoder_norm = self._encoder_norm(config=config)
        self.head = self._head(config=config)
        self.revin_layer = RevIN(input_channels=config.input_channels)

    def _head(self, *, config: Config) -> nn.Module:
        """The selected task's layers; variants with more tasks override it."""
        return _Forecasting(config=config)

    def _attention(self, *, config: Config) -> nn.Module | None:
        return None

    def _encoder_norm(self, *, config: Config) -> nn.Module | None:
        return None

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        # batch_x has shape [batch_size, input_length, input_channels].
        config = self.config
        expected_length = config.input_length + (
            config.output_length if config.calendar_channels else 0
        )
        expected_channels = config.input_channels + config.calendar_channels
        if batch_x.ndim != 3 or tuple(batch_x.shape[1:]) != (
            expected_length,
            expected_channels,
        ):
            raise ValueError(
                "iTransformer needs packed input "
                f"[batch, {expected_length}, {expected_channels}]"
            )

        history = batch_x[:, : config.input_length, : config.input_channels]
        marks = (
            batch_x[:, : config.input_length, config.input_channels :]
            if config.calendar_channels
            else None
        )
        if config.use_normalization:
            history = self.revin_layer(features=history, mode="norm")
        hidden = self.encoder_embedding(features=history, marks=marks)
        for layer in self.encoder:
            hidden = layer(features=hidden)
        if self.encoder_norm is not None:
            hidden = self.encoder_norm(hidden)
        forecast = self.head(features=hidden)
        if config.use_normalization:
            forecast = self.revin_layer(
                features=forecast,
                mode="denorm",
                output_channels=config.output_channels,
            )
        return forecast


class _Forecasting(nn.Module):
    """One projection, shared by every variate token, from `d_model` to the horizon."""

    def __init__(self, *, config: InvertedTransformer.Config) -> None:
        super().__init__()
        self.output_channels = config.output_channels
        self.projection = nn.Linear(config.d_model, config.output_length, bias=True)

    def forward(self, *, features: Tensor) -> Tensor:
        """`[batch, variates, d_model]` to `[batch, output_length, output_channels]`."""
        return self.projection(features).permute(0, 2, 1)[:, :, : self.output_channels]
