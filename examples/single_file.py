"""A model and a strategy of your own, and the command line, in one file.

    python single_file.py --config single_file.json
    python single_file.py --config single_file.json --strategy.iterations 5 --model.hidden 64

`kairots.main()` is `python -m kairots`: configs, sweeps, seeds, `--run`, `--seed`,
`--runtime.resume` and `--namespace.field value` overrides all work, and the classes
below are selectable by name because they are registered before it runs."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

import kairots
from kairots.models.base import Model
from kairots.runtime.contracts import Message
from kairots.strategies.FedAvg import FedAvg


@kairots.register(category="models")
class TinyMLP(Model):
    """One small MLP over time, shared by every channel."""

    @dataclass(kw_only=True)
    class Config:
        name: str = "TinyMLP"
        head: str = "Forecasting"
        # input_length, output_length and input_channels are filled from the data.
        input_length: int = 96
        output_length: int = 24
        input_channels: int = 7
        hidden: int = 32

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.layers = nn.Sequential(
            nn.Linear(config.input_length, config.hidden),
            nn.ReLU(),
            nn.Linear(config.hidden, config.output_length),
        )

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        # [batch, steps, channels] -> [batch, horizon, channels]
        return self.layers(batch_x.transpose(1, 2)).transpose(1, 2)


@kairots.register(category="strategies")
class FedMedian(FedAvg):
    """FedAvg with a coordinate-wise median in place of the weighted mean."""

    @dataclass(kw_only=True)
    class Config(FedAvg.Config):
        name: str = "FedMedian"

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if not any(message.tensors for message in uplinks):
            return global_params
        return {
            key: torch.stack([message.tensors[key] for message in uplinks])
            .median(dim=0)
            .values
            for key in uplinks[0].tensors
        }


if __name__ == "__main__":
    kairots.main()
