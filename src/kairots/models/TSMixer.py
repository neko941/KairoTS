"""Alternate linear mixing over time and over features, then project the window to the forecast.

Title: TSMixer: An All-MLP Architecture for Time Series Forecasting
Authors: Chen et al.
Venue: Transactions on Machine Learning Research, 2023
DOI: none
Preprint: arXiv:2303.06053v5
Code: https://github.com/google-research/google-research/tree/b58316bfe718ba898b4a6f332624186b17140061
ID: 60
Family: Model > MLP > Mixer
Tasks: Forecasting

This is the TSMixer of Google Research; the patch-based TSMixer of Ekambaram et al. (arXiv:2306.09364) is another method.
The paper is published, so the defaults follow it.
The official code (its `tsmixer/tsmixer_basic` directory) fills what the paper does not name.

Paper to code:

- RevIN per window and channel with a learnable affine, reversed on the forecast (`revin`).
- `encoder_layers` mixer layers (`_MixerLayer`).
  Time mixing is one linear map over the window, shared by all channels, with activation, dropout and a residual connection.
  Feature mixing is a two-layer MLP of width `hidden`, shared by all time steps, with its own residual connection.
- Normalization acts on both axes: `batch` keeps one statistic per time step and channel, `layer` normalizes each window.
- `pre_norm` places it before each mixing step.
  The appendix states this for the basic model although its general formulas write the norm after the residual sum (`pre_norm: false`).
- The temporal projection is one linear map from the window to the horizon, shared by all channels.
- `feature_mixing: false` is the paper's TMix-Only.
- With fewer output than input channels, the target channels are selected before the projection, as in the official code.

From the official code only: Glorot-uniform weights with zero biases, normalization epsilon 1e-3, batch norm momentum 0.01.
The defaults of `hidden`, `encoder_layers` and `dropout` are the code's too.
The paper tunes learning rate, layers, dropout and width for each dataset and horizon; the reproduction configs hold those values.
Keras tracks the biased batch variance for inference and PyTorch the unbiased one, a factor of B / (B - 1) for batch size B.

TSMixer-Ext, the variant with static and known future in_features, is not included: it has no official code.
"""

from dataclasses import dataclass
from typing import Annotated, Literal

from torch import Tensor, nn

from kairots.layers.RevIN import RevIN
from kairots.limits import Range, check
from kairots.models.base import Dropout, EncoderDepth, HiddenWidth, Model


class TSMixer(Model):
    GROUP = "MLP > Mixer"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EncoderDepth.Config, HiddenWidth.Config):
        """Chen et al.: mixer layers and the hidden width of feature mixing."""

        name: str = "TSMixer"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 512
        output_length: Annotated[int, Range(low=1)] = 96
        input_channels: Annotated[int, Range(low=1)] = 7
        output_channels: Annotated[int, Range(low=1)] = 7
        encoder_layers: Annotated[int, Range(low=1)] = 2
        hidden: Annotated[int, Range(low=1)] = 2048
        dropout: Annotated[float, Range(low=0, high=1, high_open=True)] = 0.05
        activation: Literal["relu", "gelu"] = "relu"
        norm: Literal["batch", "layer"] = "batch"
        pre_norm: bool = True
        feature_mixing: bool = True
        revin: bool = True

        def __post_init__(self) -> None:
            check(self)
            if self.output_channels > self.input_channels:
                raise ValueError("TSMixer output_channels cannot exceed input_channels")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.revin = (
            RevIN(input_channels=config.input_channels, affine=True, detach_scale=True)
            if config.revin
            else None
        )
        self.encoder = nn.ModuleList(
            _MixerLayer(config=config) for _ in range(config.encoder_layers)
        )
        self.head = _linear(
            in_features=config.input_length, out_features=config.output_length
        )

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        features = batch_x
        if self.revin is not None:
            features = self.revin(features=features, mode="norm")
        for layer in self.encoder:
            features = layer(features=features)
        features = features[..., : self.config.output_channels]
        forecast = self.head(features.transpose(1, 2)).transpose(1, 2)
        if self.revin is not None:
            forecast = self.revin(features=forecast, mode="denorm")
        return forecast


class _MixerLayer(nn.Module):
    """Time mixing, then feature mixing, on [batch, time, channels]."""

    def __init__(self, *, config: TSMixer.Config) -> None:
        super().__init__()
        self.pre_norm = config.pre_norm
        activation = nn.ReLU if config.activation == "relu" else nn.GELU
        self.time_norm = _Norm(config=config)
        self.time_linear = _linear(
            in_features=config.input_length, out_features=config.input_length
        )
        self.time_activation = nn.Sequential(activation(), nn.Dropout(config.dropout))
        self.feature_norm = _Norm(config=config) if config.feature_mixing else None
        self.feature_mixing = (
            nn.Sequential(
                _linear(in_features=config.input_channels, out_features=config.hidden),
                activation(),
                nn.Dropout(config.dropout),
                _linear(in_features=config.hidden, out_features=config.input_channels),
                nn.Dropout(config.dropout),
            )
            if config.feature_mixing
            else None
        )

    def _time_mixing(self, *, features: Tensor) -> Tensor:
        mixed = self.time_linear(features.transpose(1, 2)).transpose(1, 2)
        return self.time_activation(mixed)

    def forward(self, *, features: Tensor) -> Tensor:
        if self.pre_norm:
            features = features + self._time_mixing(features=self.time_norm(features))
        else:
            features = self.time_norm(features + self._time_mixing(features=features))
        if self.feature_mixing is None or self.feature_norm is None:
            return features
        if self.pre_norm:
            return features + self.feature_mixing(self.feature_norm(features))
        return self.feature_norm(features + self.feature_mixing(features))


class _Norm(nn.Module):
    """Batch or layer normalization over the time and channel axes together."""

    def __init__(self, *, config: TSMixer.Config) -> None:
        super().__init__()
        shape = (config.input_length, config.input_channels)
        self.norm = (
            nn.BatchNorm1d(shape[0] * shape[1], eps=1e-3, momentum=0.01)
            if config.norm == "batch"
            else nn.LayerNorm([*shape], eps=1e-3)
        )
        self.batch = config.norm == "batch"

    def forward(self, features: Tensor) -> Tensor:  # positional: nn.Module call.
        if not self.batch:
            return self.norm(features)
        return self.norm(features.flatten(1)).view_as(features)


def _linear(*, in_features: int, out_features: int) -> nn.Linear:
    """A linear layer with the initialization of the official Keras `Dense`."""
    linear = nn.Linear(in_features, out_features)
    nn.init.xavier_uniform_(linear.weight)
    nn.init.zeros_(linear.bias)
    return linear
