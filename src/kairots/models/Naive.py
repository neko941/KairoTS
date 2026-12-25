"""Naive (last value) is the persistence baseline of TSLib's short-term forecasting.
Every horizon step repeats the last observed step.

It has no parameters, so select it with the `Stateless` learner."""

from dataclasses import dataclass

from torch import Tensor

from kairots.models.base import Model


class Naive(Model):
    GROUP = "Linear > Fixed"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "Naive"
        head: str = "Forecasting"
        output_length: int = 24

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.output_length = config.output_length

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return batch_x[:, -1:, :].expand(-1, self.output_length, -1)
