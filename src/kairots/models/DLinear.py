"""Decompose a series and linearly project its trend and residual.

Title: Are Transformers Effective for Time Series Forecasting?
Authors: Zeng et al.
Venue: AAAI Conference on Artificial Intelligence, 2023
DOI: 10.1609/aaai.v37i9.26317
Preprint: arXiv:2205.13504v3
Code: https://github.com/cure-lab/LTSF-Linear/tree/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6
ID: 180
Family: Model > Linear
Tasks: Forecasting
Time complexity: L
Memory complexity: L
Test steps: 1

The heads share the decomposed body.
The forecasting head keeps the final horizon steps.
Classification flattens the input window.
Quantile heads project each channel across quantile levels.
The Gaussian and quantile heads are KairoTS extensions, not part of the paper.

Sources: Zeng et al., "Are Transformers Effective for Time Series Forecasting?", arXiv:2205.13504v3, Section 3.1 and the Appendix.
Official code: cure-lab/LTSF-Linear@0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6.

Paper to code:

- The moving-average trend and its seasonal remainder (Section 3.1) are `_SeriesDecomposition`.
  Edge replication padding keeps the length, and the seasonal part is the input minus the trend.
- The trend and seasonal temporal linear maps, summed (Section 3.1), are `_Body`.
  It maps `[batch, channels, input_length]` and returns `[batch, output_length, channels]`.
- `individual` false (the default) shares one seasonal and one trend map across channels, as in the paper.
  `individual` true gives each channel its own maps, a KairoTS extension.

The Appendix's uniform 1/L weights are only for its weight visualization.
The official model and KairoTS keep the native `nn.Linear` initialization.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

from kairots.models.base import Model, PassThrough


class DLinear(Model):
    GROUP = "Linear"

    @dataclass(kw_only=True)
    class Config:
        name: str = "DLinear"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 24
        input_channels: int = 7
        moving_average_kernel: int = 25
        individual: bool = False
        num_classes: int = 2
        num_quantiles: int = 9

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        head = _HEADS[config.head]
        self.body = _Body(config=config, output_length=head.body_length(config=config))
        self.head = head(config=config)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return self.head(features=self.body(batch_x=batch_x))

    def classification(self, *, batch_x: Tensor) -> Tensor:
        return self.head(features=self.body(batch_x=batch_x))

    def quantile(self, *, batch_x: Tensor) -> Tensor:
        return self.head(features=self.body(batch_x=batch_x))

    def gaussian(self, *, batch_x: Tensor) -> Tensor:
        return self.head(features=self.body(batch_x=batch_x))


class _Body(nn.Module):
    """Decomposed seasonal and trend maps; `output_length` is the window length for classification."""

    def __init__(self, *, config: DLinear.Config, output_length: int) -> None:
        super().__init__()
        if min(config.input_length, output_length, config.input_channels) <= 0:
            raise ValueError("DLinear dimensions must be positive")
        self.decomposition = _SeriesDecomposition(
            kernel_size=config.moving_average_kernel
        )
        self.individual = config.individual
        count = config.input_channels if config.individual else 1
        self.linear_seasonal = nn.ModuleList(
            self._linear(input_length=config.input_length, output_length=output_length)
            for _ in range(count)
        )
        self.linear_trend = nn.ModuleList(
            self._linear(input_length=config.input_length, output_length=output_length)
            for _ in range(count)
        )

    @staticmethod
    def _linear(*, input_length: int, output_length: int) -> nn.Linear:
        return nn.Linear(in_features=input_length, out_features=output_length)

    def forward(self, *, batch_x: Tensor) -> Tensor:
        seasonal, trend = self.decomposition(batch_x=batch_x)
        seasonal, trend = seasonal.transpose(1, 2), trend.transpose(1, 2)
        if self.individual:
            output = torch.stack(
                [
                    self.linear_seasonal[channel](seasonal[:, channel, :])
                    + self.linear_trend[channel](trend[:, channel, :])
                    for channel in range(seasonal.shape[1])
                ],
                dim=1,
            )
        else:
            output = self.linear_seasonal[0](seasonal) + self.linear_trend[0](trend)
        return output.transpose(1, 2)


class _SeriesDecomposition(nn.Module):
    def __init__(self, *, kernel_size: int) -> None:
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("moving_average_kernel must be a positive odd kernel size")
        self.pad = (kernel_size - 1) // 2
        self.average = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, *, batch_x: Tensor) -> tuple[Tensor, Tensor]:
        front = batch_x[:, :1, :].expand(-1, self.pad, -1)
        end = batch_x[:, -1:, :].expand(-1, self.pad, -1)
        padded = torch.cat([front, batch_x, end], dim=1)
        trend = self.average(padded.transpose(1, 2)).transpose(1, 2)
        return batch_x - trend, trend


class _Classification(nn.Module):
    """Class logits from the flattened `[input_length, channels]` body output."""

    def __init__(self, *, config: DLinear.Config) -> None:
        super().__init__()
        if config.num_classes <= 1:
            raise ValueError("num_classes must be at least 2")
        self.projection = nn.Linear(
            config.input_channels * config.input_length, config.num_classes
        )

    @staticmethod
    def body_length(*, config: DLinear.Config) -> int:
        return config.input_length

    def forward(self, *, features: Tensor) -> Tensor:
        return self.projection(features.flatten(start_dim=1))


class _Quantile(nn.Module):
    """Each channel's forecast projected across `num_quantiles` levels."""

    def __init__(self, *, config: DLinear.Config) -> None:
        super().__init__()
        self.output_length = config.output_length
        self.levels = config.num_quantiles
        self.projection = nn.Linear(
            config.output_length, config.output_length * self.levels
        )

    @staticmethod
    def body_length(*, config: DLinear.Config) -> int:
        return config.output_length

    def forward(self, *, features: Tensor) -> Tensor:
        forecast = features[:, -self.output_length :, :]
        quantiles = self.projection(forecast.transpose(1, 2)).unflatten(
            -1, (self.output_length, self.levels)
        )
        return quantiles.transpose(1, 2)


class _Gaussian(_Quantile):
    """A mean and a positive scale per step and channel."""

    def __init__(self, *, config: DLinear.Config) -> None:
        nn.Module.__init__(self)
        self.output_length = config.output_length
        self.levels = 2
        self.projection = nn.Linear(config.output_length, config.output_length * 2)

    def forward(self, *, features: Tensor) -> Tensor:
        values = super().forward(features=features)
        scale = softplus(values[..., 1]).clamp_min(torch.finfo(values.dtype).eps)
        return torch.stack([values[..., 0], scale], dim=-1)


_HEADS = {
    "Forecasting": PassThrough,
    "Classification": _Classification,
    "Quantile": _Quantile,
    "Gaussian": _Gaussian,
}
