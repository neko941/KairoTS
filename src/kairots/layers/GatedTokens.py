"""Forecast with gating modules over embedding positions and variates, shared by XLinear and its ablations.

Title: XLinear: A Lightweight and Accurate MLP-Based Model for Long-Term Time Series Forecasting with Exogenous Inputs
Authors: Chen et al.
Venue: AAAI Conference on Artificial Intelligence, 2026
DOI: 10.1609/aaai.v40i24.39121
Preprint: arXiv:2601.09237v1
Code: https://github.com/Zaiwen/XLinear/tree/8398e656e945da84a79e8b2f64af8f3f68842e19
ID: 8057
Family: Layer
Tasks: Forecasting
"""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn

from kairots.layers.RevIN import RevIN
from kairots.models.base import Model

ACTIVATIONS = ("sigmoid", "swish", "tanh", "softmax")


class Swish(nn.Module):
    """values * sigmoid(beta * values); beta = 1 is SiLU."""

    def __init__(self, *, beta: float) -> None:
        super().__init__()
        self.beta = beta

    def forward(self, values: Tensor) -> Tensor:  # positional: tensor operation.
        return values * torch.sigmoid(self.beta * values)


def gate_activation(*, config: Any) -> nn.Module:
    """The gate's output activation; the arXiv-only ablation leaves swish's beta and softmax's axis open, so both are switches."""
    if config.activation == "swish":
        return Swish(beta=config.swish_beta)
    if config.activation == "softmax":
        return nn.Softmax(dim=-1 if config.softmax_axis == "features" else -2)
    return nn.Sigmoid() if config.activation == "sigmoid" else nn.Tanh()


class GatedTokens(Model):
    """XLinear's whole forward pass; the ablations override its gates and what the head reads."""

    TASKS = ("Forecasting",)
    COVARIATES = ("past",)
    # Embedding-sized parts the head reads per endogenous variable.
    HEAD_PARTS = 2

    @dataclass(kw_only=True)
    class Config:
        """Vaswani et al.: d_model embedding width; the defaults are those of XLinear's `run_longExp.py`."""

        name: str = "GatedTokens"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 96
        input_channels: int = 7
        output_channels: int = 7
        d_model: int = 512
        # Hidden widths and dropouts of the two gating modules (the paper's t_ff, c_ff, t_dropout, c_dropout).
        temporal_hidden: int = 1
        variate_hidden: int = 1
        temporal_dropout: float = 0.0
        variate_dropout: float = 0.0
        embedding_dropout: float = 0.1
        head_dropout: float = 0.0
        # The official `usenorm`.
        use_normalization: bool = True
        activation: Literal["sigmoid", "swish", "tanh", "softmax"] = "sigmoid"
        # Unspecified by the paper (no code for this ablation): swish's beta, and whether
        # softmax normalizes over the gate's features (its last axis) or its tokens.
        swish_beta: float = 1.0
        softmax_axis: Literal["features", "tokens"] = "features"

        def __post_init__(self) -> None:
            if (
                min(
                    self.input_length,
                    self.output_length,
                    self.input_channels,
                    self.output_channels,
                    self.d_model,
                    self.temporal_hidden,
                    self.variate_hidden,
                )
                < 1
            ):
                raise ValueError(f"{self.name} lengths, channels and widths are >= 1")
            if self.output_channels > self.input_channels:
                raise ValueError(f"{self.name} output_channels exceeds input_channels")
            dropouts = (
                self.temporal_dropout,
                self.variate_dropout,
                self.embedding_dropout,
                self.head_dropout,
            )
            if not all(0 <= rate < 1 for rate in dropouts):
                raise ValueError(f"{self.name} dropouts lie in [0, 1)")
            if self.activation not in ACTIVATIONS:
                raise ValueError(
                    f"{self.name} activation is one of {list(ACTIVATIONS)}"
                )
            if self.softmax_axis not in ("features", "tokens"):
                raise ValueError(f"{self.name} softmax_axis is features or tokens")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.endogenous = self._endogenous(config=config)
        self.revin_layer = RevIN(input_channels=config.input_channels)
        self.encoder_embedding = nn.Sequential(
            OrderedDict(
                value=nn.Linear(config.input_length, config.d_model),
                dropout=nn.Dropout(config.embedding_dropout),
            )
        )
        self._build_gates(config=config)
        self.head = nn.Sequential(
            nn.Dropout(config.head_dropout),
            nn.Linear(self.HEAD_PARTS * config.d_model, config.output_length),
        )

    def _endogenous(self, *, config: Config) -> int:
        """Variates the backbone treats as endogenous."""
        return config.output_channels

    def _build_gates(self, *, config: Config) -> None:
        # In multivariate forecasting every variate is also an exogenous input.
        self.multivariate = self.endogenous == config.input_channels
        exogenous = config.input_channels - (
            0 if self.multivariate else self.endogenous
        )
        self.global_token = nn.Parameter(torch.ones(1, self.endogenous, config.d_model))
        self.temporal_gate = Gate(
            width=2 * config.d_model,
            hidden=config.temporal_hidden,
            dropout=config.temporal_dropout,
            activation=gate_activation(config=config),
        )
        self.variate_gate = Gate(
            width=exogenous + self.endogenous,
            hidden=config.variate_hidden,
            dropout=config.variate_dropout,
            activation=gate_activation(config=config),
        )

    def _gate(self, *, embedded: Tensor) -> tuple[Tensor, Tensor]:
        """Gated endogenous embeddings and global tokens, from `[batch, exogenous | endogenous, d_model]`."""
        endogenous = embedded[:, -self.endogenous :]
        exogenous = embedded if self.multivariate else embedded[:, : -self.endogenous]
        tokens = self.global_token.expand(embedded.shape[0], -1, -1)
        temporal, tokens = self.temporal_gate(
            torch.cat([endogenous, tokens], dim=-1)
        ).chunk(2, dim=-1)
        variates = torch.cat([exogenous, tokens], dim=1).transpose(1, 2)
        tokens = self.variate_gate(variates)[..., -self.endogenous :].transpose(1, 2)
        return temporal, tokens

    def _encode(self, *, embedded: Tensor) -> Tensor:
        """What the head reads for each endogenous variable."""
        return torch.cat(self._gate(embedded=embedded), dim=-1)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        # With `target_channels` the input also has NaN rows over the horizon.
        lengths = (config.input_length, config.input_length + config.output_length)
        if (
            batch_x.ndim != 3
            or batch_x.shape[1] not in lengths
            or batch_x.shape[2] != config.input_channels
        ):
            raise ValueError(
                f"{config.name} needs [batch, {config.input_length}, "
                f"{config.input_channels}], targets first, got {tuple(batch_x.shape)}"
            )
        history = batch_x[:, : config.input_length]
        if config.use_normalization:
            history = self.revin_layer(features=history, mode="norm")
        # The official layout puts the endogenous variates last; ours are first.
        history = history.roll(shifts=-config.output_channels, dims=2)
        hidden = self._encode(embedded=self.encoder_embedding(history.transpose(1, 2)))
        forecast = self.head(hidden).transpose(1, 2)[..., -config.output_channels :]
        if config.use_normalization:
            forecast = self.revin_layer(
                features=forecast,
                mode="denorm",
                output_channels=config.output_channels,
            )
        return forecast


class Gate(nn.Module):
    """Weight the last axis by a two-layer MLP of itself."""

    def __init__(
        self, *, width: int, hidden: int, dropout: float, activation: nn.Module
    ) -> None:
        super().__init__()
        self.weights = nn.Sequential(
            nn.Linear(width, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            activation,
        )

    def forward(self, features: Tensor) -> Tensor:  # positional: tensor operation.
        return features * self.weights(features)
