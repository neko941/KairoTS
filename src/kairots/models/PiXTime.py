"""Forecast across nodes that observe different variables and sampling rates.

Title: PiXTime: A Model for Federated Time Series Forecasting with Heterogeneous Data across Nodes
Authors: Zhou et al.
Venue: preprint
DOI: none
Preprint: arXiv:2601.05613v2
Code: https://github.com/WearTheClo/PiXTime/tree/564c6464c31f83076c8f811a81f3a85a6db45dea
ID: 2456
Family: Model > Transformer
Tasks: Forecasting

Paper to code:

- Every input variable is normalized per window (mean, population std + 1e-5); targets are de-normalized with their own statistics (official `use_norm`).
- Patch Embedding (local): each target series is cut into non-overlapping patches of `patch_length`.
  Each patch is mapped to `d_model` without bias and given a sinusoidal position; one learnable abstract token per target follows them.
- Variable Embedding: VELinear (local) maps each auxiliary series to one token; the VE Table (shared) adds its category's embedding.
- Auxiliary Encoder (shared): `encoder_layers` post-norm Transformer layers, then a LayerNorm.
- Target Decoder (shared): per layer only the abstract token queries cross-attention over the auxiliary tokens.
  Self-attention over patches and abstract token and a feed-forward block follow, each with residual and LayerNorm; a LayerNorm ends the decoder.
- Projection Head (local): the patch tokens (not the abstract token) are flattened and mapped to the horizon.

Forms follow the task: without `target_channels` every variable is a target and every variable an auxiliary.
That is M2M, and with one variable U2U, the target as its own auxiliary.
With `target_channels` the targets come first and the other channels are the auxiliaries (M2U).

The VE Table has `table_size` rows (official 900); `categories` names the variable category of each row, and an auxiliary channel uses its name's row.
Empty `categories` gives the auxiliaries rows by position, as the official code does.
A channel whose name is not a declared category trains a temporary node-local embedding (paper Sec. 3.3); the table never grows.

Shared modules sit under `shared.`; the `PiXTime` strategy sends only those.

Ablations (Table 5, Fig. 4):

- `abstract_token=False` (Abs): every patch token queries the cross-attention; self-attention spans all targets' patches jointly (official code).
- `head_tokens="all"` (PH): the abstract token also enters the head.
- `variable_embedding="none"` (NoVE), or `"static"`, the sinusoidal table an official comment names for the VE ablation.
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.Attention import Attention
from kairots.layers.InvertedEmbedding import InvertedEmbedding
from kairots.layers.InvertedEncoder import InvertedEncoder
from kairots.layers.PositionalEmbedding import PositionalEmbedding
from kairots.layers.RevIN import RevIN
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
    Sliceable,
)

SHARED = "shared."


class PiXTime(Model, Sliceable):
    GROUP = "Transformer"
    TASKS = ("Forecasting",)
    COVARIATES = ("past",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model embedding width and d_ff Auxiliary Encoder feedforward width.

        `decoder_feedforward` is the Target Decoder's feedforward width (official `de_d_ff`; every official run sets it to d_ff)."""

        name: str = "PiXTime"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 96
        input_channels: int = 7
        output_channels: int = 7
        # Input channel names in model order (targets first), filled from the data.
        channel_names: tuple[str, ...] = ()
        patch_length: int = 16
        d_model: int = 512
        d_ff: int = 2048
        decoder_feedforward: int = 2048
        encoder_layers: int = 1
        decoder_layers: int = 1
        attention_heads: int = 8
        activation: Literal["gelu", "relu"] = "gelu"
        use_normalization: bool = True
        abstract_token: bool = True
        head_tokens: Literal["patches", "all"] = "patches"
        variable_embedding: Literal["learnable", "static", "none"] = "learnable"
        categories: tuple[str, ...] = ()
        table_size: int = 900

        def __post_init__(self) -> None:
            if (
                min(
                    self.input_length,
                    self.output_length,
                    self.input_channels,
                    self.output_channels,
                    self.patch_length,
                    self.d_model,
                    self.encoder_layers,
                    self.decoder_layers,
                    self.attention_heads,
                )
                < 1
                or self.output_channels > self.input_channels
            ):
                raise ValueError(
                    "PiXTime dimensions must be positive, outputs <= inputs"
                )
            if self.input_length % self.patch_length:
                raise ValueError(
                    "PiXTime input_length must be a multiple of patch_length"
                )
            if self.d_model % self.attention_heads:
                raise ValueError("PiXTime d_model must divide evenly across heads")
            if self.head_tokens == "all" and not self.abstract_token:
                raise ValueError("PiXTime head_tokens 'all' needs the abstract token")
            if len(set(self.categories)) != len(self.categories) or (
                len(self.categories) > self.table_size
            ):
                raise ValueError("PiXTime categories must be unique and fit table_size")
            if self.channel_names and len(self.channel_names) != self.input_channels:
                raise ValueError("PiXTime channel_names must name every input channel")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        outputs = config.output_channels
        # M2U reads the non-target channels as auxiliaries; M2M and U2U read all.
        self.auxiliary_start = 0 if outputs == config.input_channels else outputs
        names = config.channel_names or tuple(map(str, range(config.input_channels)))
        auxiliaries = names[self.auxiliary_start :]
        known = config.categories or auxiliaries
        if not config.categories and len(known) > config.table_size:
            raise ValueError("PiXTime has more auxiliaries than VE Table rows")
        unknown = [name for name in auxiliaries if name not in known]
        # Row of each auxiliary: its category's table row, or table_size + its
        # temporary embedding.
        self.rows: Tensor
        self.register_buffer(
            "rows",
            torch.tensor(
                [
                    known.index(name)
                    if name in known
                    else config.table_size + unknown.index(name)
                    for name in auxiliaries
                ]
            ),
            persistent=False,
        )
        self.temporary = (
            nn.Parameter(torch.zeros(len(unknown), config.d_model))
            if unknown and config.variable_embedding != "none"
            else None
        )
        self.patches = config.input_length // config.patch_length
        self.patch_embedding = nn.Linear(
            config.patch_length, config.d_model, bias=False
        )
        self.position = PositionalEmbedding(
            d_model=config.d_model, max_length=self.patches
        )
        self.abstract = (
            nn.Parameter(torch.randn(1, outputs, 1, config.d_model))
            if config.abstract_token
            else None
        )
        self.patch_dropout = nn.Dropout(config.dropout)
        self.variable_embedding = InvertedEmbedding(
            input_length=config.input_length,
            d_model=config.d_model,
            dropout=config.dropout,
        )
        self.shared = _Shared(config=config)
        tokens = self.patches + (config.head_tokens == "all")
        self.head = nn.Linear(config.d_model * tokens, config.output_length)
        # Reads [d_model, tokens] flattened, d_model-major (see the naming rule).
        setattr(self.head, "width_major", True)
        self.head_dropout = nn.Dropout(config.dropout)
        self.revin = RevIN(input_channels=config.input_channels)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        history = batch_x[:, : config.input_length, : config.input_channels]
        if config.use_normalization:
            history = self.revin(features=history, mode="norm")
        batch, _, _ = history.shape
        outputs = config.output_channels
        # Patch Embedding: [batch * targets, patches (+1), d_model].
        patches = (
            history[..., :outputs]
            .permute(0, 2, 1)
            .unfold(-1, config.patch_length, config.patch_length)
        )
        tokens = self.patch_embedding(patches)
        tokens = tokens + self.position.pe
        if self.abstract is not None:
            tokens = torch.cat((tokens, self.abstract.expand(batch, -1, -1, -1)), dim=2)
        tokens = self.patch_dropout(tokens.flatten(0, 1))
        # Variable Embedding and Auxiliary Encoder: [batch, auxiliaries, d_model].
        variables = self.variable_embedding(
            features=history[..., self.auxiliary_start :]
        )
        table = self.shared.table
        if table is not None:
            if self.temporary is not None:
                table = torch.cat((table, self.temporary))
            variables = variables + table[self.rows]
        for layer in self.shared.encoder:
            variables = layer(features=variables)
        variables = self.shared.encoder_norm(variables)
        for layer in self.shared.decoder:
            tokens = layer(tokens=tokens, auxiliaries=variables, batch=batch)
        tokens = self.shared.decoder_norm(tokens).reshape(
            batch, outputs, -1, config.d_model
        )
        if config.abstract_token and config.head_tokens == "patches":
            tokens = tokens[:, :, :-1]
        # Official FlattenHead order: d_model-major over the token axis.
        forecast = self.head_dropout(
            self.head(tokens.permute(0, 1, 3, 2).flatten(2))
        ).permute(0, 2, 1)
        if config.use_normalization:
            forecast = self.revin(
                features=forecast, mode="denorm", output_channels=outputs
            )
        return forecast


class _Shared(nn.Module):
    """VE Table, Auxiliary Encoder and Target Decoder: the modules nodes share."""

    def __init__(self, *, config: PiXTime.Config) -> None:
        super().__init__()
        sinusoid = PositionalEmbedding(
            d_model=config.d_model, max_length=config.table_size
        ).pe[0]
        self.table: Tensor | None
        if config.variable_embedding == "learnable":
            self.table = nn.Parameter(sinusoid.clone())
        elif config.variable_embedding == "static":
            self.register_buffer("table", sinusoid.clone())
        else:
            self.table = None
        self.encoder = nn.ModuleList(
            InvertedEncoder(
                d_model=config.d_model,
                d_ff=config.d_ff,
                attention_heads=config.attention_heads,
                dropout=config.dropout,
                activation=config.activation,
            )
            for _ in range(config.encoder_layers)
        )
        self.encoder_norm = nn.LayerNorm(config.d_model)
        self.decoder = nn.ModuleList(
            _DecoderLayer(config=config) for _ in range(config.decoder_layers)
        )
        self.decoder_norm = nn.LayerNorm(config.d_model)


class _DecoderLayer(nn.Module):
    """Official XDecoderLayer: cross-attention (abstract token or, in Abs, every patch), self-attention, feed-forward."""

    def __init__(self, *, config: PiXTime.Config) -> None:
        super().__init__()
        self.abstract = config.abstract_token
        self.cross_attention, self.self_attention = (
            Attention(
                d_model=config.d_model,
                heads=config.attention_heads,
                sparse=False,
                dropout=config.dropout,
            )
            for _ in range(2)
        )
        self.feedforward = _FeedForward(config=config)
        self.self_attention_norm, self.cross_attention_norm, self.feedforward_norm = (
            nn.LayerNorm(config.d_model) for _ in range(3)
        )
        self.dropout = nn.Dropout(config.dropout)
        self.activation = (
            functional.gelu if config.activation == "gelu" else functional.relu
        )

    def forward(self, *, tokens: Tensor, auxiliaries: Tensor, batch: int) -> Tensor:
        """`tokens` is [batch * targets, length, d_model]; the output keeps that shape."""
        sequences, length, width = tokens.shape
        if self.abstract:
            # Each target's abstract token queries the auxiliary tokens on its own.
            query = tokens[:, -1].reshape(batch, -1, width)
            attended = self.dropout(
                self.cross_attention(
                    queries=query, keys=auxiliaries, values=auxiliaries
                )
            ).reshape(sequences, 1, width)
            abstract = self.cross_attention_norm(tokens[:, -1:] + attended)
            tokens = torch.cat((tokens[:, :-1], abstract), dim=1)
        else:
            # Abs: every patch token of every target queries, then attends jointly.
            tokens = tokens.reshape(batch, -1, width)
            tokens = self.cross_attention_norm(
                tokens
                + self.dropout(
                    self.cross_attention(
                        queries=tokens, keys=auxiliaries, values=auxiliaries
                    )
                )
            )
        tokens = self.self_attention_norm(
            tokens
            + self.dropout(
                self.self_attention(queries=tokens, keys=tokens, values=tokens)
            )
        )
        hidden = self.dropout(self.activation(self.feedforward.expand(tokens)))
        tokens = self.feedforward_norm(
            tokens + self.dropout(self.feedforward.contract(hidden))
        )
        return tokens.reshape(sequences, length, width)


class _FeedForward(nn.Module):
    """d_model -> decoder_feedforward (`expand`) -> d_model (`contract`); the layer applies activation and dropout."""

    def __init__(self, *, config: PiXTime.Config) -> None:
        super().__init__()
        self.expand = nn.Linear(config.d_model, config.decoder_feedforward)
        self.contract = nn.Linear(config.decoder_feedforward, config.d_model)
