"""Forecast or classify time series with a multi-layer GRU.

Title: Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation
Authors: Cho et al.
Venue: Conference on Empirical Methods in Natural Language Processing, 2014
DOI: 10.3115/v1/D14-1179
Preprint: arXiv:1406.1078v3
Code: none
ID: none
Family: Model > Recurrent > Standard cell
Tasks: Forecasting, Classification

Standard PyTorch `nn.GRU` backbone with default initialization via `layers/Recurrent.py`.
Forecasting and Classification heads live in `self.head` and project the final top-layer hidden state to the task outputs.
"""

from dataclasses import dataclass

from torch import nn

from kairots.layers.Recurrent import Recurrent


class GRU(Recurrent):
    GROUP = "Recurrent > Standard cell"
    TASKS = ("Forecasting", "Classification")

    @dataclass(kw_only=True)
    class Config(Recurrent.Config):
        name: str = "GRU"

    def _recurrent(self, *, config: Recurrent.Config) -> nn.RNNBase:
        return nn.GRU(
            config.input_channels,
            config.hidden,
            num_layers=config.recurrent_layers,
            batch_first=True,
            dropout=config.dropout if config.recurrent_layers > 1 else 0.0,
            bidirectional=config.bidirectional,
        )
