"""Discrete prototypical memory forecaster, the local model of FeDPM.

Title: Discrete Prototypical Memories for Federated Time Series Foundation Models
Authors: Deng et al.
Venue: preprint
DOI: none
Preprint: arXiv:2604.04475v1
Code: https://github.com/LiweiDengDavid/FeDPM/tree/9397431d4f8b894605ef70a88dde5323602da575
ID: 2431
Family: Model > Transformer
Tasks: Forecasting

Each channel is processed as an independent univariate series (paper Sec. 3.2, Encoder Module).
A window is normalized by its instance mean and standard deviation and split into non-overlapping patches of length and stride `compression_factor`.
The patches are encoded, quantized by the prototypical memory (PMR), decoded, flattened, projected to the horizon and de-normalized.
The memory is the only module the FeDPM strategy exchanges.

- Patches: the tail is replication-padded to `ceil(input_length / compression_factor)` patches (paper B_n; official `ReplicationPad1d`).
- PMR: `memory_size` prototypes, nearest-L2 retrieval and a straight-through estimator (paper Eq. 1).
  Its loss is the codebook MSE plus `commitment_cost` times the encoder MSE (paper Eq. 5, 7 and 8, beta = `commitment_cost`).
- Encoder and decoder: `transformer` (paper default), `cnn`, `fc`, `lstm` and `gru` backbones from the official code (paper Table 5).
- `reference="paper"`: SmoothL1(`beta`) between the de-normalized prediction and the target, plus the PMR loss (paper Eq. 5-8).
- `reference="code"`: the official composite loss, SmoothL1 on the normalized decoder output and on the de-normalized prediction, plus the PMR loss.
- `mustd=True` (official code only, needs `reference="code"`): an MLP predicts residuals of the target mean and deviation from the raw lookback.
  It is the official `MuStdModel` and adds two SmoothL1 terms.
"""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.RevIN import RevIN
from kairots.models.base import Model

SHARED = "pmr.embedding.weight"
USAGE = "pmr.usage"

ENCODERS = ("transformer", "cnn", "fc", "lstm", "gru")
DECODERS = ("transformer", "cnn", "fc", "lstm", "gru")


class FeDPM(Model):
    GROUP = "Transformer"
    TASKS = ("Forecasting",)
    COVARIATES = ()

    @dataclass(kw_only=True)
    class Config:
        name: str = "FeDPM"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 96
        input_channels: int = 7
        output_channels: int = 7
        compression_factor: int = 4
        memory_size: int = 256
        memory_dimension: int = 64
        commitment_cost: float = 0.25
        beta: float = 0.1
        encoder_type: Literal["transformer", "cnn", "fc", "lstm", "gru"] = "transformer"
        encoder_hidden: int = 128
        encoder_heads: int = 8
        encoder_layers: int = 2
        encoder_dropout: float = 0.1
        encoder_residual_layers: int = 2
        encoder_residual_hidden: int = 64
        rnn_layers: int = 2
        decoder_type: Literal["transformer", "cnn", "fc", "lstm", "gru"] = "transformer"
        decoder_width: int = 64
        decoder_hidden: int = 256
        decoder_heads: int = 4
        decoder_layers: int = 4
        decoder_dropout: float = 0.0
        decoder_residual_layers: int = 2
        decoder_residual_hidden: int = 64
        reference: Literal["paper", "code"] = "paper"
        mustd: bool = False
        mustd_hidden: tuple[int, ...] = (512, 512)
        mustd_dropout: float = 0.2
        revin_epsilon: float = 1e-5

        def __post_init__(self) -> None:
            if (
                min(
                    self.input_length,
                    self.output_length,
                    self.input_channels,
                    self.output_channels,
                    self.compression_factor,
                    self.memory_size,
                    self.memory_dimension,
                    self.encoder_hidden,
                    self.encoder_heads,
                    self.encoder_layers,
                    self.encoder_residual_layers,
                    self.encoder_residual_hidden,
                    self.rnn_layers,
                    self.decoder_width,
                    self.decoder_hidden,
                    self.decoder_heads,
                    self.decoder_layers,
                    self.decoder_residual_layers,
                    self.decoder_residual_hidden,
                )
                < 1
                or not self.mustd_hidden
                or min(self.mustd_hidden) < 1
            ):
                raise ValueError("FeDPM dimensions must be positive")
            if self.output_channels != self.input_channels:
                raise ValueError(
                    "FeDPM forecasts every input channel: output_channels must equal input_channels"
                )
            if self.reference not in ("paper", "code"):
                raise ValueError("FeDPM reference must be 'paper' or 'code'")
            if self.mustd and self.reference == "paper":
                raise ValueError(
                    "FeDPM MuStd has no loss in the paper: use reference='code'"
                )
            if self.encoder_type not in ENCODERS:
                raise ValueError(f"FeDPM encoder_type must be one of {ENCODERS}")
            if self.decoder_type not in DECODERS:
                raise ValueError(f"FeDPM decoder_type must be one of {DECODERS}")
            if self.compression_factor > self.input_length:
                raise ValueError("FeDPM compression_factor exceeds input_length")
            if self.memory_dimension % self.encoder_heads:
                raise ValueError("FeDPM memory_dimension must divide by encoder_heads")
            if self.decoder_width % self.decoder_heads:
                raise ValueError("FeDPM decoder_width must divide by decoder_heads")
            if self.encoder_type == "cnn" and (
                self.compression_factor not in (4, 8, 12, 16) or self.encoder_hidden < 2
            ):
                raise ValueError(
                    "FeDPM CNN encoder supports compression_factor 4, 8, 12 or 16 "
                    "and encoder_hidden >= 2"
                )
            if self.decoder_type == "cnn" and (
                self.compression_factor not in (4, 8, 12, 16) or self.decoder_hidden < 2
            ):
                raise ValueError(
                    "FeDPM CNN decoder supports compression_factor 4, 8, 12 or 16 "
                    "and decoder_hidden >= 2"
                )
            if "cnn" in (self.encoder_type, self.decoder_type) and (
                self.input_length % self.compression_factor
            ):
                raise ValueError(
                    "FeDPM CNN backbones need input_length divisible by compression_factor"
                )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.patches = math.ceil(config.input_length / config.compression_factor)
        self.encoder = _Encoder(config=config)
        self.pmr = _PMR(
            memory_size=config.memory_size,
            memory_dimension=config.memory_dimension,
            commitment_cost=config.commitment_cost,
        )
        self.decoder = _Decoder(config=config, patches=self.patches)
        self.mustd = _MuStd(config=config) if config.mustd else None
        # Official RevIN detaches both statistics (revin.py:41-42).
        self.revin_in = RevIN(
            input_channels=config.input_channels,
            epsilon=config.revin_epsilon,
            detach_scale=True,
        )
        self.revin_out = RevIN(
            input_channels=config.output_channels,
            epsilon=config.revin_epsilon,
            detach_scale=True,
        )

    def reset_usage(self) -> None:
        self.pmr.usage.zero_()

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        series = batch_x[:, : self.config.input_length, : self.config.input_channels]
        normalized = self.revin_in(features=series, mode="norm")
        codes, _, _ = self._encode(normalized=normalized)
        prediction = self._decode(codes=codes, batch=series.shape[0])
        input_mean, input_stdev = self._statistics(revin=self.revin_in)
        if self.mustd is not None:
            # Official evaluate: ytime * (ystd + stdev_in) + (ymean + mean_in), Client.py:362.
            mean, stdev = self._mustd(series=series)
            return prediction * (stdev + input_stdev) + (mean + input_mean)
        return prediction * input_stdev + input_mean

    def local_loss(self, *, batch_x: Tensor, batch_y: Tensor) -> Tensor:
        series = batch_x[:, : self.config.input_length, : self.config.input_channels]
        future = batch_y[:, : self.config.output_length, : self.config.output_channels]
        normalized = self.revin_in(features=series, mode="norm")
        codes, vq_loss, indices = self._encode(normalized=normalized)
        flat = indices.flatten()
        self.pmr.usage.scatter_add_(
            0, flat, torch.ones_like(flat, dtype=self.pmr.usage.dtype)
        )
        prediction = self._decode(codes=codes, batch=series.shape[0])
        input_mean, input_stdev = self._statistics(revin=self.revin_in)
        beta = self.config.beta
        if self.config.reference == "paper":
            denormalized = prediction * input_stdev + input_mean
            return functional.smooth_l1_loss(denormalized, future, beta=beta) + vq_loss
        normalized_future = self.revin_out(features=future, mode="norm")
        decode_loss = functional.smooth_l1_loss(
            prediction, normalized_future, beta=beta
        )
        if self.mustd is not None:
            target_mean, target_stdev = self._statistics(revin=self.revin_out)
            mean, stdev = self._mustd(series=series)
            mean_loss = functional.smooth_l1_loss(
                target_mean - input_mean, mean, beta=beta
            )
            stdev_loss = functional.smooth_l1_loss(
                target_stdev - input_stdev, stdev, beta=beta
            )
            denormalized = prediction * (stdev.detach() + input_stdev) + (
                mean.detach() + input_mean
            )
            all_loss = functional.smooth_l1_loss(denormalized, future, beta=beta)
            return decode_loss + mean_loss + stdev_loss + all_loss + vq_loss
        denormalized = prediction * input_stdev + input_mean
        all_loss = functional.smooth_l1_loss(denormalized, future, beta=beta)
        return decode_loss + all_loss + vq_loss

    @staticmethod
    def _statistics(*, revin: RevIN) -> tuple[Tensor, Tensor]:
        if revin.mean is None or revin.stdev is None:
            raise RuntimeError("FeDPM normalization statistics are unavailable")
        return revin.mean, revin.stdev

    def _encode(self, *, normalized: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, length, channels = normalized.shape
        flat = normalized.permute(0, 2, 1).reshape(batch * channels, length)
        latent = self.encoder(flat)
        quantized, loss, indices = self.pmr(latent)
        return quantized, loss, indices

    def _decode(self, *, codes: Tensor, batch: int) -> Tensor:
        rows = codes.shape[0]
        sequence = codes.permute(2, 0, 1)
        output = self.decoder(sequence).reshape(
            batch, rows // batch, self.config.output_length
        )
        return output.permute(0, 2, 1)

    def _mustd(self, *, series: Tensor) -> tuple[Tensor, Tensor]:
        """Return MuStd's predicted residuals of the target mean and standard deviation, shape (batch, 1, channels)."""
        if self.mustd is None:
            raise RuntimeError("FeDPM MuStd is disabled")
        batch, length, channels = series.shape
        flat = series.permute(0, 2, 1).reshape(batch * channels, length)
        values = self.mustd(flat).reshape(batch, channels, 2).permute(0, 2, 1)
        return values[:, 0:1], values[:, 1:2]


class _PMR(nn.Module):
    usage: Tensor

    def __init__(
        self, *, memory_size: int, memory_dimension: int, commitment_cost: float
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(memory_size, memory_dimension)
        self.embedding.weight.data.uniform_(-1.0 / memory_size, 1.0 / memory_size)
        self.commitment_cost = commitment_cost
        self.register_buffer("usage", torch.zeros(memory_size))

    def forward(  # positional: nn.Module call.
        self, series: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        values = series.permute(0, 2, 1).contiguous()
        shape = values.shape
        flat = values.reshape(-1, shape[-1])
        distances = (
            flat.square().sum(dim=1, keepdim=True)
            + self.embedding.weight.square().sum(dim=1)
            - 2.0 * flat @ self.embedding.weight.t()
        )
        indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(
            indices.shape[0], self.embedding.num_embeddings, device=flat.device
        )
        encodings.scatter_(1, indices, 1)
        quantized = encodings @ self.embedding.weight
        codebook_loss = functional.mse_loss(quantized, flat.detach())
        encoder_loss = functional.mse_loss(quantized.detach(), flat)
        loss = codebook_loss + self.commitment_cost * encoder_loss
        quantized = flat + (quantized - flat).detach()
        return (
            quantized.view(shape).permute(0, 2, 1).contiguous(),
            loss,
            indices.view(shape[0], shape[1]),
        )


class _PatchEncoder(nn.Module):
    def __init__(
        self,
        *,
        patch_length: int,
        patches: int,
        width: int,
        layers: int,
        heads: int,
        hidden: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.patch_length = patch_length
        self.projection = nn.Linear(patch_length, width)
        # Learned per-patch position (Encoder_and_Retrieval.py:242-243).
        self.position = nn.Parameter(torch.zeros(1, patches, width))
        nn.init.normal_(self.position, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=hidden,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.layers = nn.TransformerEncoder(layer, layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        patches = _patchify(series=series, patch_length=self.patch_length)
        tokens = self.projection(patches)
        tokens = self.dropout(tokens + self.position)
        return self.layers(tokens).permute(0, 2, 1)


class _FCEncoder(nn.Module):
    def __init__(
        self, *, patch_length: int, width: int, hidden: int, dropout: float
    ) -> None:
        super().__init__()
        self.patch_length = patch_length
        self.projection = nn.Linear(patch_length, width)
        self.layers = nn.Sequential(
            nn.Linear(width, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.ReLU(inplace=True),
        )

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        tokens = self.projection(
            _patchify(series=series, patch_length=self.patch_length)
        )
        return self.layers(tokens).permute(0, 2, 1)


class _RNNEncoder(nn.Module):
    def __init__(
        self,
        *,
        patch_length: int,
        width: int,
        hidden: int,
        layers: int,
        dropout: float,
        rnn_type: str,
    ) -> None:
        super().__init__()
        self.patch_length = patch_length
        self.projection = nn.Linear(patch_length, width)
        kind = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = kind(
            width,
            hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.output = nn.Linear(2 * hidden, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        tokens = self.projection(
            _patchify(series=series, patch_length=self.patch_length)
        )
        tokens, _ = self.rnn(tokens)
        return self.dropout(self.output(tokens)).permute(0, 2, 1)


class _Encoder(nn.Module):
    def __init__(self, *, config: FeDPM.Config) -> None:
        super().__init__()
        kind = config.encoder_type
        if kind == "cnn":
            self.backbone = _CNNs(
                width=config.memory_dimension,
                hidden=config.encoder_hidden,
                compression_factor=config.compression_factor,
                residual_layers=config.encoder_residual_layers,
                residual_hidden=config.encoder_residual_hidden,
            )
        elif kind == "fc":
            self.backbone = _FCEncoder(
                patch_length=config.compression_factor,
                width=config.memory_dimension,
                hidden=config.encoder_hidden,
                dropout=config.encoder_dropout,
            )
        elif kind == "transformer":
            self.backbone = _PatchEncoder(
                patch_length=config.compression_factor,
                patches=math.ceil(config.input_length / config.compression_factor),
                width=config.memory_dimension,
                layers=config.encoder_layers,
                heads=config.encoder_heads,
                hidden=config.encoder_hidden,
                dropout=config.encoder_dropout,
            )
        else:
            self.backbone = _RNNEncoder(
                patch_length=config.compression_factor,
                width=config.memory_dimension,
                hidden=config.encoder_hidden,
                layers=config.rnn_layers,
                dropout=config.encoder_dropout,
                rnn_type=kind,
            )

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        return self.backbone(series)


class _CNNs(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        hidden: int,
        compression_factor: int,
        residual_layers: int,
        residual_hidden: int,
    ) -> None:
        super().__init__()
        self.first_downsample = nn.Conv1d(
            1, hidden // 2, kernel_size=4, stride=2, padding=1
        )
        self.second_downsample = nn.Conv1d(
            hidden // 2, hidden, kernel_size=4, stride=2, padding=1
        )
        if compression_factor == 4:
            self.stack = nn.ModuleList(
                [nn.Conv1d(hidden, hidden, kernel_size=3, stride=1, padding=1)]
            )
        elif compression_factor == 8:
            self.stack = nn.ModuleList(
                [
                    nn.Conv1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
                    nn.Conv1d(hidden, hidden, kernel_size=3, stride=1, padding=1),
                ]
            )
        elif compression_factor == 12:
            self.stack = nn.ModuleList(
                [
                    nn.Conv1d(hidden, hidden, kernel_size=4, stride=3, padding=1),
                    nn.Conv1d(hidden, hidden, kernel_size=3, stride=1, padding=1),
                ]
            )
        else:
            self.stack = nn.ModuleList(
                [
                    nn.Conv1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
                    nn.Conv1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
                    nn.Conv1d(hidden, hidden, kernel_size=3, stride=1, padding=1),
                ]
            )
        self.residuals = nn.ModuleList(
            _Residual(channels=hidden, hidden=residual_hidden)
            for _ in range(residual_layers)
        )
        self.projection = nn.Conv1d(hidden, width, kernel_size=1, stride=1)

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        features = series.unsqueeze(1)
        # ReLU after every conv but the last; the residual stack ends in ReLU; no ReLU on the projection (Encoder_and_Retrieval.py:110-164, 404-407).
        features = functional.relu(self.first_downsample(features))
        features = functional.relu(self.second_downsample(features))
        for layer in self.stack[:-1]:
            features = functional.relu(layer(features))
        features = self.stack[-1](features)
        for layer in self.residuals:
            features = layer(features)
        return self.projection(functional.relu(features))


class _Residual(nn.Module):
    def __init__(self, *, channels: int, hidden: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(channels, hidden, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv1d(hidden, channels, kernel_size=1, stride=1, bias=False),
        )

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        # The official block's first ReLU is in place, so the skip path carries relu(series) (Encoder_and_Retrieval.py:383, 394).
        return functional.relu(series) + self.block(series)


class _Decoder(nn.Module):
    def __init__(self, *, config: FeDPM.Config, patches: int) -> None:
        super().__init__()
        self.kind = config.decoder_type
        self.patches = patches
        self.width = config.decoder_width
        if config.decoder_width != config.memory_dimension:
            self.projection = nn.Linear(config.memory_dimension, config.decoder_width)
        else:
            self.projection = nn.Identity()
        if self.kind == "transformer":
            self.backbone = _DecoderTransformer(config=config, patches=patches)
            self.output = nn.Linear(
                config.decoder_width * patches, config.output_length
            )
        elif self.kind == "cnn":
            self.backbone = _DecoderCNN(config=config)
            self.output = nn.Linear(
                config.decoder_width * config.input_length, config.output_length
            )
        elif self.kind == "fc":
            self.backbone = _DecoderFC(config=config, patches=patches)
            self.output = nn.Linear(
                config.decoder_width * patches, config.output_length
            )
        else:
            self.backbone = _DecoderRecurrent(config=config)
            self.output = nn.Linear(
                config.decoder_width * patches, config.output_length
            )
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        sequence = self.projection(series)
        if self.kind == "cnn":
            tokens = self.backbone(sequence.permute(1, 2, 0))
            tokens = tokens.permute(0, 2, 1)
            return self.output(tokens.flatten(start_dim=1))
        tokens = self.backbone(sequence)
        return self.output(tokens.permute(1, 0, 2).flatten(start_dim=1))


class _DecoderTransformer(nn.Module):
    def __init__(self, *, config: FeDPM.Config, patches: int) -> None:
        super().__init__()
        self.position = _PositionalEncoding(
            width=config.decoder_width, dropout=config.decoder_dropout, length=patches
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.decoder_width,
            nhead=config.decoder_heads,
            dim_feedforward=config.decoder_hidden,
            dropout=config.decoder_dropout,
            batch_first=False,
        )
        self.layers = nn.TransformerEncoder(layer, config.decoder_layers)

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        return self.layers(self.position(series))


class _DecoderCNN(nn.Module):
    def __init__(self, *, config: FeDPM.Config) -> None:
        super().__init__()
        hidden = config.decoder_hidden
        self.convolution = nn.Conv1d(
            config.decoder_width, hidden, kernel_size=3, stride=1, padding=1
        )
        self.residuals = nn.ModuleList(
            _Residual(channels=hidden, hidden=config.decoder_residual_hidden)
            for _ in range(config.decoder_residual_layers)
        )
        factor = config.compression_factor
        layers: list[nn.Module] = []
        if factor == 4:
            layers.extend(
                [
                    _transpose(hidden, hidden // 2, 4, 2, 1),
                    _transpose(hidden // 2, config.decoder_width, 4, 2, 1),
                ]
            )
        elif factor == 8:
            layers.extend(
                [
                    _transpose(hidden, hidden, 4, 2, 1),
                    _transpose(hidden, hidden // 2, 4, 2, 1),
                    _transpose(hidden // 2, config.decoder_width, 4, 2, 1),
                ]
            )
        elif factor == 12:
            layers.extend(
                [
                    _transpose(hidden, hidden, 5, 3, 1),
                    _transpose(hidden, hidden // 2, 4, 2, 1),
                    _transpose(hidden // 2, config.decoder_width, 4, 2, 1),
                ]
            )
        else:
            layers.extend(
                [
                    _transpose(hidden, hidden, 4, 2, 1),
                    _transpose(hidden, hidden, 4, 2, 1),
                    _transpose(hidden, hidden // 2, 4, 2, 1),
                    _transpose(hidden // 2, config.decoder_width, 4, 2, 1),
                ]
            )
        self.upsample = nn.ModuleList(layers)

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        features = self.convolution(series)
        for layer in self.residuals:
            features = layer(features)
        features = functional.relu(
            features
        )  # ResidualStack ends in ReLU (Encoder_and_Retrieval.py:407).
        for layer in self.upsample:
            features = functional.relu(layer(features))
        return features


class _DecoderFC(nn.Module):
    def __init__(self, *, config: FeDPM.Config, patches: int) -> None:
        super().__init__()
        self.patches = patches
        self.width = config.decoder_width
        flat_width = self.width * patches
        layers: list[nn.Module] = []
        for index in range(config.decoder_layers):
            if index == 0:
                layers.extend(
                    [
                        nn.Linear(flat_width, config.decoder_hidden),
                        nn.ReLU(inplace=True),
                        nn.Dropout(config.decoder_dropout),
                    ]
                )
            elif index == config.decoder_layers - 1:
                layers.append(nn.Linear(config.decoder_hidden, flat_width))
            else:
                layers.extend(
                    [
                        nn.Linear(config.decoder_hidden, config.decoder_hidden),
                        nn.ReLU(inplace=True),
                        nn.Dropout(config.decoder_dropout),
                    ]
                )
        self.layers = nn.Sequential(*layers)

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        batch = series.shape[1]
        values = series.permute(1, 0, 2).flatten(start_dim=1)
        values = self.layers(values)
        return values.reshape(batch, self.patches, self.width).permute(1, 0, 2)


class _DecoderRecurrent(nn.Module):
    def __init__(self, *, config: FeDPM.Config) -> None:
        super().__init__()
        self.kind = config.decoder_type
        self.projection = nn.Linear(config.decoder_width, config.decoder_hidden)
        kind = nn.LSTM if self.kind == "lstm" else nn.GRU
        self.rnn = kind(
            config.decoder_hidden,
            config.decoder_hidden,
            num_layers=config.decoder_layers,
            batch_first=False,
            dropout=(config.decoder_dropout if config.decoder_layers > 1 else 0.0),
        )
        self.output = nn.Linear(config.decoder_hidden, config.decoder_width)

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        values, _ = self.rnn(self.projection(series))
        return self.output(values)


class _MuStd(nn.Module):
    def __init__(self, *, config: FeDPM.Config) -> None:
        super().__init__()
        layers = []
        width = config.input_length + 2
        for hidden in config.mustd_hidden:
            layers.append(nn.Linear(width, hidden))
            width = hidden
        layers.append(nn.Linear(width, 2))
        self.layers = nn.Sequential(*layers)
        self.dropout = nn.Dropout(config.mustd_dropout)
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        mean = series.mean(dim=1, keepdim=True)
        stdev = torch.sqrt(series.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
        values = torch.cat((series, mean, stdev), dim=1)
        for index, layer in enumerate(self.layers):
            values = layer(values)
            if index < len(self.layers) - 1:
                values = self.dropout(functional.relu(values))
        return values


class _PositionalEncoding(nn.Module):
    encoding: Tensor

    def __init__(self, *, width: int, dropout: float, length: int) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(0, length, dtype=torch.float32).unsqueeze(1)
        divisor = torch.exp(
            torch.arange(0, width, 2, dtype=torch.float32)
            * (-math.log(10000.0) / width)
        )
        encoding = torch.zeros(length, width)
        encoding[:, 0::2] = torch.sin(position * divisor)
        encoding[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer("encoding", encoding.unsqueeze(1))

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        return self.dropout(series + self.encoding[: series.shape[0]])


def _patchify(*, series: Tensor, patch_length: int) -> Tensor:
    padding = 0
    if series.shape[-1] < patch_length:
        padding = patch_length - series.shape[-1]
    elif series.shape[-1] % patch_length:
        padding = patch_length - series.shape[-1] % patch_length
    if padding:
        series = functional.pad(series, (0, padding), mode="replicate")
    return series.unfold(dimension=-1, size=patch_length, step=patch_length)


def _transpose(  # positional: mirrors the nn.ConvTranspose1d argument order.
    channels_in: int, channels_out: int, kernel: int, stride: int, padding: int
) -> nn.ConvTranspose1d:
    return nn.ConvTranspose1d(
        channels_in, channels_out, kernel_size=kernel, stride=stride, padding=padding
    )
