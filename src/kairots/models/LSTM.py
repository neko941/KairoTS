"""Forecast or classify time series with a multi-layer LSTM.

Title: Long Short-Term Memory
Authors: Hochreiter and Schmidhuber
Venue: Neural Computation, 1997
DOI: 10.1162/neco.1997.9.8.1735
Preprint: none
Code: none
ID: none
Family: Model > Recurrent > Standard cell
Tasks: Forecasting, Classification
Time complexity: L
Memory complexity: L
Test steps: L

Standard PyTorch `nn.LSTM` backbone with default initialization via `layers/Recurrent.py`.
Forecasting and Classification heads live in `self.head` and project the final top-layer hidden state to the task outputs.
"""

from dataclasses import dataclass

from torch import nn

from kairots.layers.Recurrent import Recurrent


class LSTM(Recurrent):
    GROUP = "Recurrent > Standard cell"
    TASKS = ("Forecasting", "Classification")

    @dataclass(kw_only=True)
    class Config(Recurrent.Config):
        name: str = "LSTM"

    def _recurrent(self, *, config: Recurrent.Config) -> nn.RNNBase:
        return nn.LSTM(
            config.input_channels,
            config.hidden,
            num_layers=config.recurrent_layers,
            batch_first=True,
            dropout=config.dropout if config.recurrent_layers > 1 else 0.0,
            bidirectional=config.bidirectional,
        )
