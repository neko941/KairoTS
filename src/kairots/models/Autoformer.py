"""Decompose series and aggregate time delays using autocorrelation.

Title: Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting
Authors: Wu et al.
Venue: Conference on Neural Information Processing Systems, 2021
DOI: none
Preprint: arXiv:2106.13008v5
Code: https://github.com/thuml/Autoformer/tree/51c7d416ae120b805fd5beef2f4ccf7de496a6ff
ID: 100
Family: Model > Transformer
Tasks: Forecasting
OpenReview: https://openreview.net/forum?id=eMglPQVfRZ
Time complexity: L log L
Memory complexity: L log L
Test steps: 1

The paper is published, so the defaults follow it; the official code fills the widths, the calendar embedding and the aggregation details.

- Series decomposition: a `moving_average`-step moving average (edges replicated) splits a series into seasonal and trend parts.
- The decoder starts from the history's last `label_length` steps: seasonal part followed by zeros, trend part followed by the history mean.
- Values and calendar marks are embedded without positions (`layers/DataEmbedding.py`).
- Auto-Correlation (Sec. 3.2) replaces attention: FFT cross-correlation of queries and keys per head and channel.
  It keeps the top `correlation_factor * ln L` delays (`factor` in the reference), weights them by softmax and sums the rolled values.
  In training the delays are chosen once per batch (the reference speed-up); in evaluation per series.
- Encoder layers: Auto-Correlation and a bias-free kernel-1 feed-forward, each followed by decomposition that drops the trend.
  The encoder ends with the seasonal LayerNorm (LayerNorm minus its time mean).
- Decoder layers: self and cross Auto-Correlation and the feed-forward, each decomposed.
  The three trends are summed, projected by a circular kernel-3 convolution and accumulated onto the trend.
  The seasonal output is normalized and projected linearly; the forecast is seasonal plus trend.

Defaults are the reference's: d_model 512, d_ff 2048, 8 heads, 2 encoder and 1 decoder layers, moving average 25, dropout 0.05, GELU.
The correlation factor defaults to 1; the scripts use 3.
"""

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.DataEmbedding import DataEmbedding, split_input, validate_calendar
from kairots.layers.SeriesDecomposition import decompose
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
    Sliceable,
)


class Autoformer(Model, Sliceable):
    GROUP = "Transformer"
    TASKS = ("Forecasting",)
    COVARIATES = ("calendar",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model/d_ff; Autoformer: decomposition and Auto-Correlation."""

        name: str = "Autoformer"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 96
        label_length: int = 48
        input_channels: int = 7
        calendar_channels: int = 0
        calendar_embedding: Literal["timeF", "fixed", "learned"] = "timeF"
        d_model: int = 512
        d_ff: int = 2048
        attention_heads: int = 8
        encoder_layers: int = 2
        decoder_layers: int = 1
        moving_average: int = 25
        correlation_factor: int = 1
        dropout: float = 0.05
        activation: Literal["gelu", "relu"] = "gelu"

        def __post_init__(self) -> None:
            if not 0 < self.label_length <= self.input_length:
                raise ValueError("Autoformer needs 0 < label_length <= input_length")
            if self.d_model % self.attention_heads:
                raise ValueError("Autoformer d_model must divide by attention_heads")
            if (
                min(self.encoder_layers, self.decoder_layers, self.correlation_factor)
                < 1
            ):
                raise ValueError(
                    "Autoformer layer counts and correlation_factor must be positive"
                )
            if self.moving_average < 1 or self.moving_average % 2 == 0:
                raise ValueError("Autoformer moving_average must be odd")
            if self.calendar_embedding not in ("timeF", "fixed", "learned"):
                raise ValueError(
                    "Autoformer calendar_embedding is timeF, fixed or learned"
                )

    @staticmethod
    def validate(*, experiment: Any) -> None:
        validate_calendar(
            experiment=experiment, embedding=experiment.model.calendar_embedding
        )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.encoder_embedding, self.decoder_embedding = (
            DataEmbedding(
                input_channels=config.input_channels,
                d_model=config.d_model,
                dropout=config.dropout,
                calendar_channels=config.calendar_channels,
                calendar_embedding=config.calendar_embedding,
                positional=False,
            )
            for _ in range(2)
        )
        self.encoder = nn.ModuleList(
            _EncoderLayer(config=config) for _ in range(config.encoder_layers)
        )
        self.encoder_norm = _SeasonalNorm(width=config.d_model)
        self.decoder = nn.ModuleList(
            _DecoderLayer(config=config) for _ in range(config.decoder_layers)
        )
        self.decoder_norm = _SeasonalNorm(width=config.d_model)
        self.projection = nn.Linear(config.d_model, config.input_channels)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        history, encoder_marks, decoder_marks = split_input(
            batch_x=batch_x, config=config
        )
        mean = history.mean(dim=1, keepdim=True).expand(-1, config.output_length, -1)
        seasonal, trend = decompose(features=history, kernel=config.moving_average)
        trend = torch.cat([trend[:, -config.label_length :], mean], dim=1)
        seasonal = torch.cat(
            [seasonal[:, -config.label_length :], torch.zeros_like(mean)], dim=1
        )
        encoded = self.encoder_embedding(features=history, marks=encoder_marks)
        for layer in self.encoder:
            encoded = layer(encoded)
        encoded = self.encoder_norm(encoded)
        hidden = self.decoder_embedding(features=seasonal, marks=decoder_marks)
        for layer in self.decoder:
            hidden, residual_trend = layer(hidden, encoded)
            trend = trend + residual_trend
        output = self.projection(self.decoder_norm(hidden)) + trend
        return output[:, -config.output_length :]


class _SeasonalNorm(nn.Module):
    """Reference `my_Layernorm`: LayerNorm, then subtract its mean over time."""

    def __init__(self, *, width: int) -> None:
        super().__init__()
        self.layernorm = nn.LayerNorm(width)

    def forward(self, features: Tensor) -> Tensor:  # positional: nn.Module call.
        normalized = self.layernorm(features)
        return normalized - normalized.mean(dim=1, keepdim=True)


class _AutoCorrelation(nn.Module):
    """Reference `AutoCorrelationLayer` over `AutoCorrelation` (period discovery and time-delay aggregation)."""

    def __init__(self, *, config: Autoformer.Config) -> None:
        super().__init__()
        width = config.d_model
        self.heads = config.attention_heads
        self.correlation_factor = config.correlation_factor
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def forward(  # positional: nn.Module call.
        self, queries: Tensor, keys: Tensor
    ) -> Tensor:
        batch, length, width = queries.shape
        sources = keys.shape[1]
        heads = self.heads
        query = self.query(queries).view(batch, length, heads, -1)
        key = self.key(keys).view(batch, sources, heads, -1)
        value = self.value(keys).view(batch, sources, heads, -1)
        if length > sources:
            pad = query.new_zeros(batch, length - sources, heads, query.shape[-1])
            key, value = torch.cat([key, pad], dim=1), torch.cat([value, pad], dim=1)
        else:
            key, value = key[:, :length], value[:, :length]
        # [batch, heads, channels, length]
        query, key, value = (
            part.permute(0, 2, 3, 1).contiguous() for part in (query, key, value)
        )
        correlation = torch.fft.irfft(
            torch.fft.rfft(query, dim=-1) * torch.conj(torch.fft.rfft(key, dim=-1)),
            n=length,
            dim=-1,
        )
        top = int(self.correlation_factor * math.log(length))
        # Mean over heads and channels: [batch, length].
        mean = correlation.mean(dim=1).mean(dim=1)
        aggregated = torch.zeros_like(value)
        if self.training:
            delays = torch.topk(mean.mean(dim=0), top, dim=-1)[1]
            weights = torch.softmax(mean[:, delays], dim=-1)
            for index in range(top):
                rolled = torch.roll(value, -int(delays[index]), -1)
                aggregated = aggregated + rolled * weights[:, index].view(-1, 1, 1, 1)
        else:
            scores, delays = torch.topk(mean, top, dim=-1)
            weights = torch.softmax(scores, dim=-1)
            doubled = value.repeat(1, 1, 1, 2)
            steps = torch.arange(length, device=value.device)
            for index in range(top):
                positions = (steps + delays[:, index : index + 1]).view(batch, 1, 1, -1)
                gathered = torch.gather(
                    doubled,
                    -1,
                    positions.expand(-1, value.shape[1], value.shape[2], -1),
                )
                aggregated = aggregated + gathered * weights[:, index].view(-1, 1, 1, 1)
        attended = aggregated.permute(0, 3, 1, 2).reshape(batch, length, width)
        return self.output(attended)


class _FeedForward(nn.Module):
    def __init__(self, *, config: Autoformer.Config) -> None:
        super().__init__()
        self.expand = nn.Conv1d(config.d_model, config.d_ff, kernel_size=1, bias=False)
        self.contract = nn.Conv1d(
            config.d_ff, config.d_model, kernel_size=1, bias=False
        )
        self.dropout = nn.Dropout(config.dropout)
        self.activation = (
            functional.relu if config.activation == "relu" else functional.gelu
        )

    def forward(self, features: Tensor) -> Tensor:  # positional: nn.Module call.
        hidden = self.dropout(self.activation(self.expand(features.transpose(1, 2))))
        return self.dropout(self.contract(hidden).transpose(1, 2))


class _EncoderLayer(nn.Module):
    def __init__(self, *, config: Autoformer.Config) -> None:
        super().__init__()
        self.kernel = config.moving_average
        self.attention = _AutoCorrelation(config=config)
        self.feedforward = _FeedForward(config=config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, features: Tensor) -> Tensor:  # positional: nn.Module call.
        features = features + self.dropout(self.attention(features, features))
        features, _ = decompose(features=features, kernel=self.kernel)
        seasonal, _ = decompose(
            features=features + self.feedforward(features), kernel=self.kernel
        )
        return seasonal


class _DecoderLayer(nn.Module):
    def __init__(self, *, config: Autoformer.Config) -> None:
        super().__init__()
        self.kernel = config.moving_average
        self.self_attention = _AutoCorrelation(config=config)
        self.cross_attention = _AutoCorrelation(config=config)
        self.feedforward = _FeedForward(config=config)
        self.dropout = nn.Dropout(config.dropout)
        self.projection = nn.Conv1d(
            config.d_model,
            config.input_channels,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )

    def forward(  # positional: nn.Module call.
        self, features: Tensor, encoded: Tensor
    ) -> tuple[Tensor, Tensor]:
        features = features + self.dropout(self.self_attention(features, features))
        features, trend1 = decompose(features=features, kernel=self.kernel)
        features = features + self.dropout(self.cross_attention(features, encoded))
        features, trend2 = decompose(features=features, kernel=self.kernel)
        features, trend3 = decompose(
            features=features + self.feedforward(features), kernel=self.kernel
        )
        trend = self.projection((trend1 + trend2 + trend3).transpose(1, 2))
        return features, trend.transpose(1, 2)
