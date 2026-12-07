"""Forecast time series with segment-wise recurrence and parallel or recurrent decoding.

Title: SegRNN: Segment Recurrent Neural Network for Long-Term Time-Series Forecasting
Authors: Lin et al.
Venue: IEEE Internet of Things Journal, 2026
DOI: 10.1109/JIOT.2025.3647705
Preprint: arXiv:2308.11200v1
Code: https://github.com/lss-1138/SegRNN/tree/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f
ID: 351
Family: Model > Recurrent
Tasks: Forecasting

Channel-independent forecasting over non-overlapping time segments of length `segment_length`.
Each channel subtracts its last value (`revin=False`) or uses non-affine `RevIN` (`revin=True`).
Segments are embedded linearly with ReLU and encoded by a single-layer shared recurrent cell (`cell` `"gru"`, `"lstm"`, or `"rnn"`).
`decoding="pmf"` runs one parallel recurrent step conditioned on learned relative and optional channel embeddings (`channel_embedding`).
`decoding="rmf"` unrolls predicted segments recurrently instead.
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from kairots.layers.RevIN import RevIN
from kairots.models.base import Dropout, Model


class SegRNN(Model):
    GROUP = "Recurrent"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config):
        """Vaswani et al.: d_model segment embedding and recurrent hidden width."""

        name: str = "SegRNN"
        head: str = "Forecasting"
        input_length: int = 720
        output_length: int = 96
        input_channels: int = 7
        d_model: int = 512
        segment_length: int = 48
        dropout: float = 0.5
        cell: Literal["gru", "lstm", "rnn"] = "gru"
        decoding: Literal["pmf", "rmf"] = "pmf"
        channel_embedding: bool = True
        revin: bool = False

        def __post_init__(self) -> None:
            if (
                min(
                    self.input_length,
                    self.output_length,
                    self.input_channels,
                    self.d_model,
                    self.segment_length,
                )
                < 1
            ):
                raise ValueError(
                    "SegRNN lengths, channels, and widths must be positive"
                )
            if self.input_length % self.segment_length:
                raise ValueError("SegRNN input_length must divide by segment_length")
            if self.output_length % self.segment_length:
                raise ValueError("SegRNN output_length must divide by segment_length")
            if not 0.0 <= self.dropout < 1.0:
                raise ValueError("SegRNN dropout must lie in [0, 1)")
            if self.cell not in ("gru", "lstm", "rnn"):
                raise ValueError("SegRNN cell must be gru, lstm, or rnn")
            if self.decoding not in ("pmf", "rmf"):
                raise ValueError("SegRNN decoding must be pmf or rmf")
            if (
                self.decoding == "pmf"
                and self.channel_embedding
                and self.d_model % 2 != 0
            ):
                raise ValueError(
                    "SegRNN needs even d_model when channel_embedding is enabled"
                )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: SegRNN.Config = config
        self.input_segments = config.input_length // config.segment_length
        self.output_segments = config.output_length // config.segment_length
        self.segment_embedding = nn.Sequential(
            nn.Linear(config.segment_length, config.d_model),
            nn.ReLU(),
        )
        cells = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}
        self.recurrent: nn.RNNBase = cells[config.cell](
            config.d_model,
            config.d_model,
            num_layers=1,
            bias=True,
            batch_first=True,
            bidirectional=False,
        )
        self.relative_position: nn.Parameter | None = None
        self.channel_position: nn.Parameter | None = None
        if config.decoding == "pmf":
            if config.channel_embedding:
                self.relative_position = nn.Parameter(
                    torch.randn(self.output_segments, config.d_model // 2)
                )
                self.channel_position = nn.Parameter(
                    torch.randn(config.input_channels, config.d_model // 2)
                )
            else:
                self.relative_position = nn.Parameter(
                    torch.randn(self.output_segments, config.d_model)
                )
        self.head = _Head(
            d_model=config.d_model,
            segment_length=config.segment_length,
            dropout=config.dropout,
        )
        self.revin: RevIN | None = (
            RevIN(
                input_channels=config.input_channels,
                epsilon=1e-5,
                affine=False,
                detach_scale=True,
                subtract_last=False,
            )
            if config.revin
            else None
        )

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        if batch_x.ndim != 3 or tuple(batch_x.shape[1:]) != (
            config.input_length,
            config.input_channels,
        ):
            raise ValueError(
                f"SegRNN expects [batch, {config.input_length}, {config.input_channels}]"
            )
        batch_size = batch_x.shape[0]
        last_step: Tensor | None = None
        if self.revin is not None:
            normalized = self.revin(features=batch_x, mode="norm").permute(0, 2, 1)
        else:
            last_step = batch_x[:, -1:, :].detach()
            normalized = (batch_x - last_step).permute(0, 2, 1)

        embedded = self.segment_embedding(
            normalized.reshape(-1, self.input_segments, config.segment_length)
        )
        _, state = self.recurrent(embedded)

        if config.decoding == "rmf":
            forecast = self._decode_recurrent(batch_size=batch_size, state=state)
        else:
            forecast = self._decode_parallel(batch_size=batch_size, state=state)

        forecast = forecast.permute(0, 2, 1)
        if self.revin is not None:
            return self.revin(features=forecast, mode="denorm")
        assert last_step is not None
        return forecast + last_step

    def _decode_recurrent(
        self, *, batch_size: int, state: Tensor | tuple[Tensor, Tensor]
    ) -> Tensor:
        segments = []
        current_state = state
        for _ in range(self.output_segments):
            hidden = (
                current_state[0] if isinstance(current_state, tuple) else current_state
            )
            segment = self.head(features=hidden).permute(1, 0, 2)
            segments.append(segment)
            step_input = self.segment_embedding(segment)
            _, current_state = self.recurrent(step_input, current_state)
        return (
            torch.stack(segments, dim=1)
            .squeeze(2)
            .reshape(batch_size, self.config.input_channels, self.config.output_length)
        )

    def _decode_parallel(
        self, *, batch_size: int, state: Tensor | tuple[Tensor, Tensor]
    ) -> Tensor:
        config = self.config
        assert self.relative_position is not None
        if self.channel_position is not None:
            relative_part = self.relative_position.unsqueeze(0).repeat(
                config.input_channels, 1, 1
            )
            channel_part = self.channel_position.unsqueeze(1).repeat(
                1, self.output_segments, 1
            )
            positions = (
                torch.cat((relative_part, channel_part), dim=-1)
                .view(-1, 1, config.d_model)
                .repeat(batch_size, 1, 1)
            )
        else:
            positions = self.relative_position.repeat(
                batch_size * config.input_channels, 1
            ).unsqueeze(1)

        if isinstance(state, tuple):
            repeated_hidden = (
                state[0].repeat(1, 1, self.output_segments).view(1, -1, config.d_model),
                state[1].repeat(1, 1, self.output_segments).view(1, -1, config.d_model),
            )
        else:
            repeated_hidden = state.repeat(1, 1, self.output_segments).view(
                1, -1, config.d_model
            )

        _, decoded_state = self.recurrent(positions, repeated_hidden)
        decoded_hidden = (
            decoded_state[0] if isinstance(decoded_state, tuple) else decoded_state
        )
        return self.head(features=decoded_hidden).reshape(
            batch_size, config.input_channels, config.output_length
        )


class _Head(nn.Module):
    """Dropout followed by linear segment projection."""

    def __init__(self, *, d_model: int, segment_length: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.projection = nn.Linear(d_model, segment_length)

    def forward(self, *, features: Tensor) -> Tensor:
        return self.projection(self.dropout(features))
