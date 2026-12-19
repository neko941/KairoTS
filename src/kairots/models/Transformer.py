"""Forecast with an encoder-decoder transformer.

Title: Attention Is All You Need
Authors: Vaswani et al.
Venue: Conference on Neural Information Processing Systems, 2017
DOI: none
Preprint: arXiv:1706.03762v7
Code: none
ID: 4
Family: Model > Transformer
Tasks: Machine translation, Constituency parsing
Time complexity: L^2
Memory complexity: L^2
Test steps: L

Reference: thuml/Autoformer@51c7d416ae120b805fd5beef2f4ccf7de496a6ff, `models/Transformer.py`.
It is the forecasting baseline of Autoformer, FEDformer and their successors.

- Encoder and decoder inputs are embedded by `layers/DataEmbedding.py` with sinusoidal positions and calendar marks.
- `encoder_layers` post-norm layers of full multi-head self-attention and a kernel-1 convolutional feed-forward, then a LayerNorm.
- The decoder reads the last `label_length` history values followed by zeros, with the calendar of those steps and of the horizon.
  `decoder_layers` layers apply causal self-attention, cross-attention to the encoder and the feed-forward, then a LayerNorm and a linear projection.
- No instance normalization: the model sees the dataset-scaled values, as in the reference.
- Classification follows the Time-Series-Library port (thuml/Time-Series-Library@4e938a1767106324dd753b2a44832bf870a0252e, `models/Transformer.py`).
  It embeds values with positions and no calendar, runs the encoder, applies GELU and dropout, flattens [input_length, d_model] and projects to class logits.
  It builds no decoder; its layers live in `self.head`.
  The reference's padding-mask product is the identity for fixed-length series and is left out.

Defaults are the reference's: d_model 512, d_ff 2048, 8 heads, 2 encoder and 1 decoder layers, dropout 0.05, GELU, label length 48.

Two switches serve NeFL's depth scaling (Kang et al., arXiv:2308.07761v3); off, the model is unchanged.
`step_sizes` gives every encoder layer a learnable scalar on its attention branch and one on its feed-forward branch, both starting at 1.
NeFL writes Y + s * SA(Y) and Y + s * FFN(Y); here the scaled branch enters the reference's post-norm residual.
`kept_layers` builds only the listed encoder layers; a skipped layer is an identity, so the kept layers keep their indices and names.
"""

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.DataEmbedding import DataEmbedding, split_input, validate_calendar
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
    Sliceable,
)


class Transformer(Model, Sliceable):
    GROUP = "Transformer"
    TASKS = ("Forecasting", "Classification")
    COVARIATES = ("calendar",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model/d_ff; the reference forecasting setup."""

        name: str = "Transformer"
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
        dropout: float = 0.05
        activation: Literal["gelu", "relu"] = "gelu"
        num_classes: int = 2
        step_sizes: bool = False
        kept_layers: tuple[int, ...] = ()

        def __post_init__(self) -> None:
            if list(self.kept_layers) != sorted(set(self.kept_layers)) or any(
                not 0 <= index < self.encoder_layers for index in self.kept_layers
            ):
                raise ValueError(
                    "Transformer kept_layers are increasing encoder layer indices"
                )
            if self.d_model % self.attention_heads:
                raise ValueError("Transformer d_model must divide by attention_heads")
            if self.encoder_layers < 1:
                raise ValueError("Transformer layer counts must be positive")
            if self.head == "Classification":
                if self.num_classes < 2:
                    raise ValueError("Transformer classification needs 2 classes")
                if self.calendar_channels:
                    raise ValueError("Transformer classification reads no calendar")
            else:
                if not 0 < self.label_length <= self.input_length:
                    raise ValueError(
                        "Transformer needs 0 < label_length <= input_length"
                    )
                if min(self.decoder_layers, self.output_length) < 1:
                    raise ValueError("Transformer layer counts must be positive")
            if self.calendar_embedding not in ("timeF", "fixed", "learned"):
                raise ValueError(
                    "Transformer calendar_embedding is timeF, fixed or learned"
                )

    @staticmethod
    def validate(*, experiment: Any) -> None:
        validate_calendar(
            experiment=experiment, embedding=experiment.model.calendar_embedding
        )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        embeddings = (
            DataEmbedding(
                input_channels=config.input_channels,
                d_model=config.d_model,
                dropout=config.dropout,
                calendar_channels=config.calendar_channels,
                calendar_embedding=config.calendar_embedding,
                positional=True,
            )
            for _ in range(2)
        )
        self.encoder_embedding = next(embeddings)
        if config.head == "Forecasting":
            # Forecasting keeps its checkpoint keys: the decoder sits beside the encoder.
            self.decoder_embedding = next(embeddings)
        kept = set(config.kept_layers or range(config.encoder_layers))
        self.encoder = nn.ModuleList(
            _EncoderLayer(config=config) if index in kept else nn.Identity()
            for index in range(config.encoder_layers)
        )
        self.encoder_norm = nn.LayerNorm(config.d_model)
        if config.head == "Forecasting":
            self.decoder = nn.ModuleList(
                _DecoderLayer(config=config) for _ in range(config.decoder_layers)
            )
            self.decoder_norm = nn.LayerNorm(config.d_model)
            self.projection = nn.Linear(config.d_model, config.input_channels)
        else:
            self.head = _Classification(config=config)

    def encode(self, *, history: Tensor, marks: Tensor | None) -> Tensor:
        encoded = self.encoder_embedding(features=history, marks=marks)
        for layer in self.encoder:
            encoded = layer(encoded)
        return self.encoder_norm(encoded)

    def classification(self, *, batch_x: Tensor) -> Tensor:
        if batch_x.ndim != 3 or tuple(batch_x.shape[1:]) != (
            self.config.input_length,
            self.config.input_channels,
        ):
            raise ValueError("Transformer classification needs [batch, time, channel]")
        return self.head(features=self.encode(history=batch_x, marks=None))

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        history, encoder_marks, decoder_marks = split_input(
            batch_x=batch_x, config=config
        )
        encoded = self.encode(history=history, marks=encoder_marks)
        future = history.new_zeros(
            history.shape[0], config.output_length, history.shape[2]
        )
        decoder_input = torch.cat([history[:, -config.label_length :], future], dim=1)
        hidden = self.decoder_embedding(features=decoder_input, marks=decoder_marks)
        for layer in self.decoder:
            hidden = layer(hidden, encoded)
        output = self.projection(self.decoder_norm(hidden))
        return output[:, -config.output_length :]


class _Attention(nn.Module):
    """Reference `AttentionLayer` over `FullAttention`, optionally causal."""

    def __init__(self, *, config: Transformer.Config, causal: bool) -> None:
        super().__init__()
        width = config.d_model
        self.heads = config.attention_heads
        self.causal = causal
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(config.dropout)

    def forward(  # positional: nn.Module call.
        self, queries: Tensor, keys: Tensor
    ) -> Tensor:
        batch, length, width = queries.shape
        sources = keys.shape[1]
        head = width // self.heads
        query = (
            self.query(queries).view(batch, length, self.heads, head).transpose(1, 2)
        )
        key = self.key(keys).view(batch, sources, self.heads, head).transpose(1, 2)
        value = self.value(keys).view(batch, sources, self.heads, head).transpose(1, 2)
        scores = query @ key.transpose(-1, -2)
        if self.causal:
            mask = torch.ones(length, sources, dtype=torch.bool, device=queries.device)
            scores = scores.masked_fill(mask.triu(diagonal=1), float("-inf"))
        weights = self.dropout(torch.softmax(scores * head**-0.5, dim=-1))
        attended = (weights @ value).transpose(1, 2).reshape(batch, length, width)
        return self.output(attended)


class _FeedForward(nn.Module):
    """Kernel-1 convolutions d_model -> d_ff -> d_model with dropout."""

    def __init__(self, *, config: Transformer.Config, bias: bool = True) -> None:
        super().__init__()
        self.expand = nn.Conv1d(config.d_model, config.d_ff, kernel_size=1, bias=bias)
        self.contract = nn.Conv1d(config.d_ff, config.d_model, kernel_size=1, bias=bias)
        self.dropout = nn.Dropout(config.dropout)
        self.activation = (
            functional.relu if config.activation == "relu" else functional.gelu
        )

    def forward(self, features: Tensor) -> Tensor:  # positional: nn.Module call.
        hidden = self.dropout(self.activation(self.expand(features.transpose(1, 2))))
        return self.dropout(self.contract(hidden).transpose(1, 2))


class _EncoderLayer(nn.Module):
    def __init__(self, *, config: Transformer.Config) -> None:
        super().__init__()
        self.attention = _Attention(config=config, causal=False)
        self.feedforward = _FeedForward(config=config)
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.feedforward_norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        if config.step_sizes:
            self.attention_step = nn.Parameter(torch.ones(()))
            self.feedforward_step = nn.Parameter(torch.ones(()))

    def forward(self, features: Tensor) -> Tensor:  # positional: nn.Module call.
        attended = self.dropout(self.attention(features, features))
        if hasattr(self, "attention_step"):
            attended = self.attention_step * attended
        features = self.attention_norm(features + attended)
        update = self.feedforward(features)
        if hasattr(self, "feedforward_step"):
            update = self.feedforward_step * update
        return self.feedforward_norm(features + update)


class _DecoderLayer(nn.Module):
    def __init__(self, *, config: Transformer.Config) -> None:
        super().__init__()
        self.self_attention = _Attention(config=config, causal=True)
        self.cross_attention = _Attention(config=config, causal=False)
        self.feedforward = _FeedForward(config=config)
        self.self_attention_norm = nn.LayerNorm(config.d_model)
        self.cross_attention_norm = nn.LayerNorm(config.d_model)
        self.feedforward_norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(  # positional: nn.Module call.
        self, features: Tensor, encoded: Tensor
    ) -> Tensor:
        features = self.self_attention_norm(
            features + self.dropout(self.self_attention(features, features))
        )
        features = self.cross_attention_norm(
            features + self.dropout(self.cross_attention(features, encoded))
        )
        return self.feedforward_norm(features + self.feedforward(features))


class _Classification(nn.Module):
    """Time-Series-Library classification output: GELU, dropout, flatten, linear."""

    def __init__(self, *, config: Transformer.Config) -> None:
        super().__init__()
        self.dropout = nn.Dropout(config.dropout)
        self.projection = nn.Linear(
            config.input_length * config.d_model, config.num_classes
        )

    def forward(self, *, features: Tensor) -> Tensor:
        return self.projection(self.dropout(functional.gelu(features)).flatten(1))
