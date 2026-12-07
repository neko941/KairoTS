"""Forecast or classify time series with a multi-layer Elman RNN.

Title: Finding Structure in Time
Authors: Elman
Venue: Cognitive Science, 1990
DOI: 10.1207/s15516709cog1402_1
Preprint: none
Code: none
ID: none
Family: Model > Recurrent
Tasks: Forecasting, Classification

Standard PyTorch `nn.RNN` backbone with `nonlinearity` (`"tanh"` or `"relu"`) and default initialization via `layers/Recurrent.py`.
Forecasting and Classification heads live in `self.head` and project the final top-layer hidden state to the task outputs.
"""

from dataclasses import dataclass
from typing import Literal

from torch import nn

from kairots.layers.Recurrent import Recurrent


class RNN(Recurrent):
    GROUP = "Recurrent"
    TASKS = ("Forecasting", "Classification")

    @dataclass(kw_only=True)
    class Config(Recurrent.Config):
        name: str = "RNN"
        nonlinearity: Literal["tanh", "relu"] = "tanh"

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.nonlinearity not in ("tanh", "relu"):
                raise ValueError("RNN nonlinearity must be tanh or relu")

    def __init__(self, *, config: Config) -> None:
        self.nonlinearity = config.nonlinearity
        super().__init__(config=config)

    def _recurrent(self, *, config: Recurrent.Config) -> nn.RNNBase:
        return nn.RNN(
            config.input_channels,
            config.hidden,
            num_layers=config.recurrent_layers,
            nonlinearity=self.nonlinearity,
            batch_first=True,
            dropout=config.dropout if config.recurrent_layers > 1 else 0.0,
            bidirectional=config.bidirectional,
        )
