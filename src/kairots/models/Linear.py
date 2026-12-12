"""Apply one linear map over time to each channel.

Title: Are Transformers Effective for Time Series Forecasting?
Authors: Zeng et al.
Venue: AAAI Conference on Artificial Intelligence, 2023
DOI: 10.1609/aaai.v37i9.26317
Preprint: arXiv:2205.13504v3
Code: https://github.com/cure-lab/LTSF-Linear/tree/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6
ID: 180
Family: Model > Linear
Tasks: Forecasting

Zeng et al., "Are Transformers Effective for Time Series Forecasting?", AAAI 2023, arXiv:2205.13504.
Official source: cure-lab/LTSF-Linear, `models/Linear.py`.
`individual` gives every channel its own map, as the official option does.
Classification is a KairoTS head, as in DLinear: the map keeps the window length, then a linear layer reads the flattened window.
"""

from dataclasses import dataclass

from torch import Tensor, nn

from kairots.layers.TemporalLinear import TemporalLinear
from kairots.models.base import Model, PassThrough


class Linear(Model):
    GROUP = "Linear"

    @dataclass(kw_only=True)
    class Config:
        name: str = "Linear"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 24
        input_channels: int = 7
        individual: bool = False
        num_classes: int = 2

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.temporal = TemporalLinear(
            input_length=config.input_length,
            output_length=_HEADS[config.head].body_length(config=config),
            input_channels=config.input_channels,
            individual=config.individual,
        )
        self.head = _HEADS[config.head](config=config)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return self.head(features=self.temporal(batch_x=batch_x))

    def classification(self, *, batch_x: Tensor) -> Tensor:
        return self.head(features=self.temporal(batch_x=batch_x))


class _Classification(nn.Module):
    """Class logits from the flattened `[input_length, channels]` window."""

    def __init__(self, *, config: Linear.Config) -> None:
        super().__init__()
        if config.num_classes <= 1:
            raise ValueError("num_classes must be at least 2")
        self.projection = nn.Linear(
            config.input_length * config.input_channels, config.num_classes
        )

    @staticmethod
    def body_length(*, config: Linear.Config) -> int:
        return config.input_length

    def forward(self, *, features: Tensor) -> Tensor:
        return self.projection(features.flatten(start_dim=1))


_HEADS = {"Forecasting": PassThrough, "Classification": _Classification}
