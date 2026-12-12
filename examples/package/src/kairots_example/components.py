"""A model and a strategy declared in pyproject.toml, so no `register` call is needed."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from kairots.models.base import Model
from kairots.runtime.contracts import Message
from kairots.strategies.FedAvg import FedAvg


class ResidualMLP(Model):
    """A linear map over time plus a small MLP correction, shared by every channel."""

    GROUP = "MLP"

    @dataclass(kw_only=True)
    class Config:
        name: str = "ResidualMLP"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 24
        input_channels: int = 7
        hidden: int = 32

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.linear = nn.Linear(config.input_length, config.output_length)
        self.correction = nn.Sequential(
            nn.Linear(config.input_length, config.hidden),
            nn.GELU(),
            nn.Linear(config.hidden, config.output_length),
        )

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        series = batch_x.transpose(1, 2)
        return (self.linear(series) + self.correction(series)).transpose(1, 2)


class FedTrimmedMean(FedAvg):
    """FedAvg that drops the largest and smallest client value of every coordinate."""

    @dataclass(kw_only=True)
    class Config(FedAvg.Config):
        name: str = "FedTrimmedMean"
        # Client values dropped at each end of every coordinate.
        trim: int = 1

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if not any(message.tensors for message in uplinks):
            return global_params
        trim = self.config.trim if len(uplinks) > 2 * self.config.trim else 0
        aggregated = {}
        for key in uplinks[0].tensors:
            values = torch.stack([message.tensors[key] for message in uplinks])
            ordered = values.sort(dim=0).values
            aggregated[key] = ordered[trim : len(uplinks) - trim].mean(dim=0)
        return aggregated
