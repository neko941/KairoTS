"""Forecast long sequences with sparse attention and a shortened encoder sequence.

Title: Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting
Authors: Zhou et al.
Venue: AAAI Conference on Artificial Intelligence, 2021
DOI: 10.1609/aaai.v35i12.17325
Preprint: arXiv:2012.07436v3
Code: https://github.com/zhouhaoyi/Informer2020/tree/257967ed9cdef9b4139476d9cb7fdb3f41525e97
ID: 69
Family: Model > Transformer
Tasks: Forecasting
Time complexity: L log L
Memory complexity: L log L
Test steps: 1

The paper's three-layer encoder and last-quarter one-layer replica feed two decoder layers.
Learned calendar stamps accompany scalar convolution and the cited Transformer's window-local sinusoidal positions.
The latter resolves the printed positional formula's inconsistent index range.
Cross-attention is full; encoder and masked decoder self-attention use ProbSparse sampling.

Calendar order is MonthOfYear, DayOfMonth, DayOfWeek, HourOfDay, optionally MinuteOfHour (15-minute buckets).
The native normalized calendar is inverted to categories.
Only history values reach the encoder/decoder.
Future values are zero placeholders.
Future calendar marks remain available.

Paper to code:

- Value, positional and calendar embeddings are `_DataEmbedding`: a circular scalar convolution and window-local zero-based sinusoidal positions.
  Month, day and hour (and optionally quarter-hour) get categorical embeddings.
- ProbSparse attention (Eqs. 3-4, Algorithm 1) is in `layers/Attention.py`.
  It samples `factor * ceil(log L)` keys per query and keeps the top sparse queries; unsampled score entries are zero.
  Decoder self-attention uses a causal cumulative-sum context.
- The distilled encoder is `_Encoder`: two length-halving convolution and max-pool stages on the main path.
  The replica reads the last quarter of the embedded history, and both encoded paths are concatenated.
- The decoder layer is `_DecoderLayer`: masked self-attention, dense cross-attention and a positionwise feed-forward, with eight heads by default.
- The decoder input is the last `label_length` history values plus zero future values; future calendar marks stay visible.

Defaults: `d_model` 512, `d_ff` 2048, 16 encoder heads, 8 decoder heads and sampling factor 5.
Projection, initialization, normalization and calendar-vocabulary details the paper omits follow the pinned author code.
Sparse query sampling stays stochastic at evaluation.
Positions restart at zero in each window, use base 10,000 and alternate sine and cosine channels, as in the cited Transformer and the author code.
TSLib's Informer differs: another encoder/decoder depth, ProbSparse cross-attention and a continuous calendar projection.
The source choices are in docs/explanation/notes.md (Informer source choices).
"""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.Attention import Attention
from kairots.layers.PositionalEmbedding import PositionalEmbedding
from kairots.models.base import Dropout, EmbeddingDimensions, Model, Sliceable


class Informer(Model, Sliceable):
    GROUP = "Transformer"
    TASKS = ("Forecasting",)
    COVARIATES = ("past", "calendar")

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config):
        """Vaswani et al.: d_model embedding width and d_ff feedforward width."""

        name: str = "Informer"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 96
        label_length: int = 48
        input_channels: int = 7
        output_channels: int = 7
        calendar_channels: int = 4
        d_model: int = 512
        d_ff: int = 2048
        encoder_heads: int = 16
        decoder_heads: int = 8
        sampling_factor: int = 5

        def __post_init__(self) -> None:
            if self.input_length < 4 or not 0 < self.label_length < self.input_length:
                raise ValueError(
                    "Informer needs input_length >= 4 and "
                    "0 < label_length < input_length"
                )
            if (
                min(
                    self.output_length,
                    self.input_channels,
                    self.output_channels,
                    self.d_model,
                    self.d_ff,
                    self.encoder_heads,
                    self.decoder_heads,
                    self.sampling_factor,
                )
                < 1
            ):
                raise ValueError("Informer dimensions and counts must be positive")
            if self.output_channels > self.input_channels:
                raise ValueError(
                    "Informer output_channels cannot exceed input_channels"
                )
            if (
                self.d_model % 2
                or self.d_model % self.encoder_heads
                or self.d_model % self.decoder_heads
            ):
                raise ValueError(
                    "Informer d_model must be even and divisible by both head counts"
                )
            if self.calendar_channels not in (4, 5) or not 0 <= self.dropout < 1:
                raise ValueError(
                    "Informer needs 4 or 5 calendar channels and dropout in [0, 1)"
                )

    @staticmethod
    def validate(*, experiment: Any) -> None:
        calendar = ("MonthOfYear", "DayOfMonth", "DayOfWeek", "HourOfDay")
        if tuple(experiment.task.calendar) not in (
            calendar,
            (*calendar, "MinuteOfHour"),
        ):
            raise ValueError(
                "Informer needs calendar ordered MonthOfYear, DayOfMonth, "
                "DayOfWeek, HourOfDay, optionally MinuteOfHour"
            )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.encoder_embedding = _DataEmbedding(
            input_channels=config.input_channels,
            calendar_channels=config.calendar_channels,
            d_model=config.d_model,
            max_length=config.input_length,
            dropout=config.dropout,
        )
        self.decoder_embedding = _DataEmbedding(
            input_channels=config.input_channels,
            calendar_channels=config.calendar_channels,
            d_model=config.d_model,
            max_length=config.label_length + config.output_length,
            dropout=config.dropout,
        )
        self.encoder = _Encoder(
            d_model=config.d_model,
            d_ff=config.d_ff,
            heads=config.encoder_heads,
            sampling_factor=config.sampling_factor,
            dropout=config.dropout,
        )
        self.decoder = nn.ModuleList(
            _DecoderLayer(
                d_model=config.d_model,
                d_ff=config.d_ff,
                heads=config.decoder_heads,
                sampling_factor=config.sampling_factor,
                dropout=config.dropout,
            )
            for _ in range(2)
        )
        self.decoder_norm = nn.LayerNorm(config.d_model)
        self.projection = nn.Linear(config.d_model, config.output_channels)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        expected = (
            config.input_length + config.output_length,
            config.input_channels + config.calendar_channels,
        )
        if batch_x.ndim != 3 or tuple(batch_x.shape[1:]) != expected:
            raise ValueError(
                f"Informer needs packed input [batch, {expected[0]}, {expected[1]}]"
            )
        history = batch_x[:, : config.input_length, : config.input_channels]
        marks = batch_x[..., config.input_channels :]
        encoded = self.encoder(
            features=self.encoder_embedding(
                features=history, marks=marks[:, : config.input_length]
            )
        )
        future = history.new_zeros(
            history.size(0), config.output_length, config.input_channels
        )
        decoder_values = torch.cat([history[:, -config.label_length :], future], dim=1)
        hidden = self.decoder_embedding(
            features=decoder_values,
            marks=marks[:, config.input_length - config.label_length :],
        )
        for layer in self.decoder:
            hidden = layer(features=hidden, encoded=encoded)
        return self.projection(self.decoder_norm(hidden))[:, -config.output_length :]


class _DataEmbedding(nn.Module):
    def __init__(
        self,
        *,
        input_channels: int,
        calendar_channels: int,
        d_model: int,
        max_length: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.value = nn.Conv1d(
            input_channels, d_model, kernel_size=3, padding=1, padding_mode="circular"
        )
        nn.init.kaiming_normal_(
            self.value.weight, mode="fan_in", nonlinearity="leaky_relu"
        )
        self.position = PositionalEmbedding(d_model=d_model, max_length=max_length)
        self.calendar = nn.ModuleList(
            nn.Embedding(count, d_model)
            for count in (13, 32, 7, 24, 4)[:calendar_channels]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, *, features: Tensor, marks: Tensor) -> Tensor:
        embedded = self.value(features.transpose(1, 2)).transpose(1, 2)
        embedded = embedded + self.position(features=features)
        for index, (embedding, scale, offset) in enumerate(
            zip(self.calendar, (11, 30, 6, 23, 59), (1, 1, 0, 0, 0))
        ):
            categories = ((marks[..., index] + 0.5) * scale).round().long() + offset
            if index == 4:
                categories = categories // 15
            embedded = embedded + embedding(categories)
        return self.dropout(embedded)


class _Distillation(nn.Module):
    def __init__(self, *, d_model: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(
                d_model, d_model, kernel_size=3, padding=1, padding_mode="circular"
            ),
            nn.BatchNorm1d(d_model),
            nn.ELU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

    def forward(self, *, features: Tensor) -> Tensor:
        return self.layers(features.transpose(1, 2)).transpose(1, 2)


class _FeedForward(nn.Module):
    def __init__(self, *, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.expand = nn.Linear(d_model, d_ff)
        self.contract = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, *, features: Tensor) -> Tensor:
        hidden = self.dropout(functional.gelu(self.expand(features)))
        return self.dropout(self.contract(hidden))


class _DecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        d_ff: int,
        heads: int,
        sampling_factor: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_attention = Attention(
            d_model=d_model,
            heads=heads,
            sparse=True,
            causal=True,
            sampling_factor=sampling_factor,
            dropout=dropout,
        )
        self.cross_attention = Attention(
            d_model=d_model, heads=heads, sparse=False, dropout=dropout
        )
        self.feedforward = _FeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        self.self_attention_norm = nn.LayerNorm(d_model)
        self.cross_attention_norm = nn.LayerNorm(d_model)
        self.feedforward_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, *, features: Tensor, encoded: Tensor) -> Tensor:
        hidden = self.self_attention_norm(
            features
            + self.dropout(
                self.self_attention(queries=features, keys=features, values=features)
            )
        )
        hidden = self.cross_attention_norm(
            hidden
            + self.dropout(
                self.cross_attention(queries=hidden, keys=encoded, values=encoded)
            )
        )
        return self.feedforward_norm(hidden + self.feedforward(features=hidden))


class _EncoderLayer(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        d_ff: int,
        heads: int,
        sampling_factor: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention = Attention(
            d_model=d_model,
            heads=heads,
            sparse=True,
            sampling_factor=sampling_factor,
            dropout=dropout,
        )
        self.feedforward = _FeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        self.attention_norm = nn.LayerNorm(d_model)
        self.feedforward_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, *, features: Tensor) -> Tensor:
        hidden = self.attention_norm(
            features
            + self.dropout(
                self.attention(queries=features, keys=features, values=features)
            )
        )
        return self.feedforward_norm(hidden + self.feedforward(features=hidden))


class _Encoder(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        d_ff: int,
        heads: int,
        sampling_factor: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.main = nn.ModuleList(
            _EncoderLayer(
                d_model=d_model,
                d_ff=d_ff,
                heads=heads,
                sampling_factor=sampling_factor,
                dropout=dropout,
            )
            for _ in range(3)
        )
        self.distillation = nn.ModuleList(
            _Distillation(d_model=d_model) for _ in range(2)
        )
        self.replica = _EncoderLayer(
            d_model=d_model,
            d_ff=d_ff,
            heads=heads,
            sampling_factor=sampling_factor,
            dropout=dropout,
        )
        self.main_norm = nn.LayerNorm(d_model)
        self.replica_norm = nn.LayerNorm(d_model)

    def forward(self, *, features: Tensor) -> Tensor:
        hidden = features
        for layer, distillation in zip(self.main, self.distillation):
            hidden = distillation(features=layer(features=hidden))
        hidden = self.main_norm(self.main[-1](features=hidden))
        replica = self.replica_norm(
            self.replica(features=features[:, -(features.size(1) // 4) :])
        )
        return torch.cat([hidden, replica], dim=1)
