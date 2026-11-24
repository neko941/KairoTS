"""NLinear: subtract the last history step, map each channel over time, add it back.

Zeng et al., "Are Transformers Effective for Time Series Forecasting?", AAAI 2023, arXiv:2205.13504.
Official source: cure-lab/LTSF-Linear, `models/NLinear.py`.
The subtracted step is detached, so no gradient flows through it, as in the official implementation."""

from dataclasses import dataclass

from torch import Tensor

from kairots.layers.TemporalLinear import TemporalLinear
from kairots.models.base import Model


class NLinear(Model):
    @dataclass(kw_only=True)
    class Config:
        name: str = "NLinear"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 24
        input_channels: int = 7
        individual: bool = False

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.temporal = TemporalLinear(
            input_length=config.input_length,
            output_length=config.output_length,
            input_channels=config.input_channels,
            individual=config.individual,
        )

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        last = batch_x[:, -1:, :].detach()
        return self.temporal(batch_x=batch_x - last) + last
