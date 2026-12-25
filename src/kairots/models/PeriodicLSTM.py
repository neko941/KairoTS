"""Forecast from the latest steps and the same hour of earlier days.

Title: Dual Attention-Based Federated Learning for Wireless Traffic Prediction
Authors: Zhang et al.
Venue: IEEE Conference on Computer Communications, 2021
DOI: 10.1109/INFOCOM42981.2021.9488883
Preprint: arXiv:2110.05183v1
Code: https://github.com/chuanting/FedDA/tree/facbc04f0d6a9223ce8304093fdfea0af7dbce6d
ID: 1766
Family: Model > Recurrent > Standard cell
Tasks: Forecasting

The network of FedDA's experiments (`utils/models.py`).
One LSTM reads the `closeness` latest steps; a second reads the steps `day_steps`, `2 * day_steps`, ... before the first target.
Both read the most recent step first, as the authors' windows are built.
Their last outputs are added, and one linear layer gives the forecast.
`input_length` must reach back `days * day_steps` steps.
The authors' network also holds two scalar weights that no computation uses; they are left out.
"""

from dataclasses import dataclass
from typing import Annotated

import torch
from torch import Tensor, nn

from kairots.limits import Range, check
from kairots.models.base import Dropout, HiddenWidth, Model


class PeriodicLSTM(Model):
    GROUP = "Recurrent > Standard cell"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(HiddenWidth.Config, Dropout.Config):
        name: str = "PeriodicLSTM"
        head: str = "Forecasting"
        input_length: int = 72
        output_length: Annotated[int, Range(low=1)] = 1
        input_channels: int = 1
        output_channels: int = 1
        closeness: Annotated[int, Range(low=1)] = 3
        # Earlier days read; 0 leaves the second LSTM out.
        days: Annotated[int, Range(low=0)] = 3
        day_steps: Annotated[int, Range(low=1)] = 24
        hidden: Annotated[int, Range(low=1)] = 64
        recurrent_layers: Annotated[int, Range(low=1)] = 2
        dropout: Annotated[float, Range(low=0.0, high=1.0, high_open=True)] = 0.2

        def __post_init__(self) -> None:
            check(self)
            reach = max(self.closeness, self.days * self.day_steps)
            if self.input_length < reach:
                raise ValueError(f"PeriodicLSTM needs input_length of at least {reach}")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: PeriodicLSTM.Config = config
        self.closeness = self._recurrent(config=config)
        self.period = self._recurrent(config=config) if config.days else None
        self.projection = nn.Linear(
            config.hidden, config.output_length * config.output_channels
        )

    @staticmethod
    def _recurrent(*, config: Config) -> nn.LSTM:
        return nn.LSTM(
            config.input_channels,
            config.hidden,
            num_layers=config.recurrent_layers,
            batch_first=True,
            dropout=config.dropout if config.recurrent_layers > 1 else 0.0,
        )

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        latest = batch_x[:, -config.closeness :].flip(1)
        features = self.closeness(latest)[0][:, -1]
        if self.period is not None:
            lags = torch.arange(1, config.days + 1, device=batch_x.device)
            days = batch_x[:, batch_x.shape[1] - lags * config.day_steps]
            features = features + self.period(days)[0][:, -1]
        return self.projection(features).view(
            len(batch_x), config.output_length, config.output_channels
        )
