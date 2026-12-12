"""Your own model, strategy and dataset, kept outside KairoTS.

`run.py` imports this file and runs them; `python -m kairots list` never sees it."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn

import kairots
from kairots.data.kinds.Multivariate import Multivariate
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


@kairots.register(category="data/sources")
@dataclass(kw_only=True)
class SineWaves(Multivariate):
    """Noisy sine waves made on the fly, one client per phase; no download."""

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "SineWaves"
        input_channels: tuple[str, ...] = ("a", "b")
        clients: int = 3
        steps: int = 400

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return []

    @classmethod
    def load(cls, *, config: Config) -> "SineWaves":
        generator = np.random.default_rng(0)
        time = np.arange(config.steps)
        clients = []
        for client in range(config.clients):
            phase = 2 * math.pi * client / config.clients
            clients.append(
                (
                    f"client{client}",
                    pl.DataFrame(
                        {
                            "date": time,
                            **{
                                channel: np.sin(time / (8 + index) + phase)
                                + 0.05 * generator.standard_normal(config.steps)
                                for index, channel in enumerate(config.input_channels)
                            },
                        }
                    ),
                )
            )
        return cls(
            name="SineWaves",
            input_channels=config.input_channels,
            timestamps={name: tuple(time.tolist()) for name, _ in clients},
            clients=clients,
            manifest_fields={"raw_files": [], "frequency": "steps"},
        )
