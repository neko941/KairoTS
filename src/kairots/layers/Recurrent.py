"""Shared stacked recurrent backbone for `RNN`, `LSTM`, and `GRU`.

Inputs are `[batch, input_length, input_channels]`.
The recurrent encoder runs over the time axis and reads the top layer's final hidden state.
Bidirectional models concatenate the final forward and backward top-layer hidden states.
Inter-layer dropout applies only when `recurrent_layers > 1`, and final-state dropout runs before the task head in `self.head`.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from kairots.models.base import Dropout, HiddenWidth, Model


class Recurrent(Model):
    GROUP = "Recurrent"
    TASKS = ("Forecasting", "Classification")

    @dataclass(kw_only=True)
    class Config(HiddenWidth.Config, Dropout.Config):
        name: str = "Recurrent"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 24
        input_channels: int = 7
        output_channels: int = 7
        hidden: int = 128
        recurrent_layers: int = 2
        dropout: float = 0.0
        bidirectional: bool = False
        num_classes: int = 2

        def __post_init__(self) -> None:
            if (
                min(
                    self.input_length,
                    self.input_channels,
                    self.hidden,
                    self.recurrent_layers,
                )
                < 1
            ):
                raise ValueError(
                    "Recurrent lengths, channels, hidden, and layers must be positive"
                )
            if not 0.0 <= self.dropout < 1.0:
                raise ValueError("Recurrent dropout must lie in [0, 1)")
            if self.head == "Forecasting":
                if min(self.output_length, self.output_channels) < 1:
                    raise ValueError(
                        "Recurrent forecasting output length and channels must be positive"
                    )
                if self.output_channels > self.input_channels:
                    raise ValueError(
                        "Recurrent output_channels cannot exceed input_channels"
                    )
            elif min(self.output_length, self.output_channels) < 0:
                raise ValueError(
                    "Recurrent output length and channels must be nonnegative"
                )
            if self.head == "Classification" and self.num_classes < 2:
                raise ValueError("Recurrent classification needs at least 2 classes")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: Recurrent.Config = config
        self.recurrent: nn.RNNBase = self._recurrent(config=config)
        self.dropout = nn.Dropout(p=config.dropout)
        self.head: nn.Module = _HEADS[config.head](config=config)

    def _recurrent(self, *, config: Config) -> nn.RNNBase:
        raise NotImplementedError

    def _encode(self, *, batch_x: Tensor) -> Tensor:
        if (
            batch_x.ndim != 3
            or batch_x.shape[1] < 1
            or batch_x.shape[2] != self.config.input_channels
        ):
            raise ValueError("Recurrent expects [batch, time, input_channels] inputs")
        _, state = self.recurrent(batch_x)
        hidden = state[0] if isinstance(state, tuple) else state
        features = (
            torch.cat((hidden[-2], hidden[-1]), dim=-1)
            if self.config.bidirectional
            else hidden[-1]
        )
        return self.dropout(features)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return self.head(features=self._encode(batch_x=batch_x))

    def classification(self, *, batch_x: Tensor) -> Tensor:
        return self.head(features=self._encode(batch_x=batch_x))


class _Forecasting(nn.Module):
    """Linear projection from the final hidden state to `[output_length, output_channels]`."""

    def __init__(self, *, config: Recurrent.Config) -> None:
        super().__init__()
        width = config.hidden * (2 if config.bidirectional else 1)
        self.output_length = config.output_length
        self.output_channels = config.output_channels
        self.projection = nn.Linear(
            width, config.output_length * config.output_channels
        )

    def forward(self, *, features: Tensor) -> Tensor:
        return self.projection(features).view(
            features.shape[0], self.output_length, self.output_channels
        )


class _Classification(nn.Module):
    """Linear projection from the final hidden state to class logits."""

    def __init__(self, *, config: Recurrent.Config) -> None:
        super().__init__()
        width = config.hidden * (2 if config.bidirectional else 1)
        self.projection = nn.Linear(width, config.num_classes)

    def forward(self, *, features: Tensor) -> Tensor:
        return self.projection(features)


_HEADS = {"Forecasting": _Forecasting, "Classification": _Classification}
