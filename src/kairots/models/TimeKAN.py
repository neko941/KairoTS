"""Forecast across frequency scales with learnable mixing.

Title: TimeKAN: KAN-based Frequency Decomposition Learning Architecture for Long-term Time Series Forecasting
Authors: Huang et al.
Venue: International Conference on Learning Representations, 2025
DOI: none
Preprint: none
Code: https://github.com/huangst21/TimeKAN/tree/3a7c366a9e8547fd8840c5d27f25ee3e30615e33
ID: none
Family: Model > KAN
Tasks: Forecasting
OpenReview: https://openreview.net/forum?id=ZcK9ydOxHK

Each variate is forecast independently.
Average pooling builds `k` levels.
`encoder_layers` rounds of Cascaded Frequency Decomposition, M-KAN learning, and Frequency Mixing rebuild them.
Linear layers map the highest level to the horizon.
`reference: "paper"` follows the published paper where it and the official code disagree.
`reference: "code"` follows the code used for the paper's tables.
Lines whose behavior comes from the code are commented `official code:` or `paper vs code:` in this directory.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from kairots.layers.RevIN import RevIN
from kairots.models.base import Dropout, EncoderDepth, Model

REFERENCES = ("paper", "code")


class TimeKAN(Model):
    GROUP = "KAN"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(EncoderDepth.Config, Dropout.Config):
        """TimeKAN settings use `d_model` as the paper's embedding dimension D.
        See Vaswani et al., *Attention Is All You Need*, d_model."""

        name: str = "TimeKAN"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 96
        input_channels: int = 7
        d_model: int = 16
        # k - 1 pooled levels below the input (official `down_sampling_layers`).
        down_sampling_layers: int = 2
        # Average-pooling window d (official `down_sampling_window`).
        down_sampling_window: int = 2
        # Lowest Chebyshev order b (official `begin_order`, default 1).
        lowest_order: int = 1
        reference: str = "paper"

        def __post_init__(self) -> None:
            if self.head != "Forecasting":
                raise ValueError("TimeKAN has only a Forecasting head")
            if self.reference not in REFERENCES:
                raise ValueError(f"TimeKAN reference must be one of {REFERENCES}")
            if self.down_sampling_layers < 1 or self.down_sampling_window < 2:
                raise ValueError("TimeKAN needs >= 1 pooled level and a window >= 2")
            # paper vs code: the paper pads before pooling (eq. 1) without saying how;
            # the code pools without padding and floors. Paper mode accepts only
            # lengths the pooling divides, where both agree.
            if self.reference == "paper" and self.input_length % (
                self.down_sampling_window**self.down_sampling_layers
            ):
                raise ValueError(
                    "TimeKAN paper mode needs input_length divisible by "
                    "down_sampling_window ** down_sampling_layers (padding unspecified)"
                )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        code = config.reference == "code"
        levels = config.down_sampling_layers + 1
        squashes = 2 if code else 1
        self.pool = nn.AvgPool1d(config.down_sampling_window)
        # official code: every level is RevIN-normalized with its own affine (paper
        # silent); only the input level's statistics undo the forecast.
        self.normalizations = [
            RevIN(input_channels=config.input_channels, affine=True, detach_scale=True)
            for _ in range(levels)
        ]
        self.normalization_modules = nn.ModuleList(self.normalizations)
        self.embedding = _ValueEmbedding(
            d_model=config.d_model, dropout=config.dropout, convolutional=code
        )
        self.decompositions = nn.ModuleList(
            _FrequencyDecomposition() for _ in range(config.encoder_layers)
        )
        self.mixings = nn.ModuleList(
            _FrequencyMixing(
                d_model=config.d_model,
                levels=levels,
                lowest_order=config.lowest_order,
                squashes=squashes,
            )
            for _ in range(config.encoder_layers)
        )
        # official code: the paper's "simple linear layer" (eq. 11) is a time
        # projection input_length -> output_length, then d_model -> 1.
        self.time_projection = nn.Linear(config.input_length, config.output_length)
        self.channel_projection = nn.Linear(config.d_model, 1)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        batch, _, channels = batch_x.shape
        series = batch_x.transpose(1, 2)
        levels = [batch_x]
        for _ in range(self.config.down_sampling_layers):
            series = self.pool(series)
            levels.append(series.transpose(1, 2))
        embedded = []
        for normalization, level in zip(self.normalizations, levels, strict=True):
            level = normalization(features=level, mode="norm")
            rows = level.transpose(1, 2).reshape(batch * channels, -1, 1)
            embedded.append(self.embedding(features=rows))
        for decomposition, mixing in zip(
            self.decompositions, self.mixings, strict=True
        ):
            embedded = mixing(bands=decomposition(levels=embedded))
        highest = self.time_projection(embedded[0].transpose(1, 2)).transpose(1, 2)
        forecast = self.channel_projection(highest).reshape(
            batch, channels, self.config.output_length
        )
        return self.normalizations[0](features=forecast.transpose(1, 2), mode="denorm")


class _ChebyshevKAN(nn.Module):
    orders: Tensor

    """`out_o = sum_j sum_i Theta[j, o, i] T_i(tanh(x_j))`.

    `T_i(z) = cos(i arccos z)`.
    """

    def __init__(
        self, *, input_size: int, output_size: int, order: int, squashes: int
    ) -> None:
        super().__init__()
        self.output_size = output_size
        self.squashes = squashes
        self.coefficients = nn.Parameter(
            torch.empty(input_size, output_size, order + 1)
        )
        # official code: the paper gives no initialization;
        # N(0, 1 / (in * (order + 1))).
        nn.init.normal_(self.coefficients, mean=0.0, std=1 / (input_size * (order + 1)))
        self.register_buffer("orders", torch.arange(0, order + 1, 1))

    def forward(self, *, features: Tensor) -> Tensor:
        shape = features.shape
        flat = features.reshape(-1, shape[-1])
        flat = flat.unsqueeze(-1).expand(-1, -1, self.coefficients.shape[-1])
        # paper vs code: the paper squashes once, T_i(tanh(x)) (eq. 7); the official
        # code applies tanh twice. `squashes` is 1 (paper) or 2 (code).
        for _ in range(self.squashes):
            flat = torch.tanh(flat)
        basis = (torch.acos(flat) * self.orders).cos()
        output = torch.einsum("bid,iod->bo", basis, self.coefficients)
        return output.reshape(*shape[:-1], self.output_size)


class _FrequencyUpsampling:
    @staticmethod
    def apply(*, features: Tensor, length: int, target_length: int) -> Tensor:
        """Zero-pad the rFFT of `[rows, length, d_model]` to `target_length`, then invert it."""
        spectrum = torch.fft.rfft(features.transpose(1, 2), dim=2)
        padded = torch.zeros(
            spectrum.shape[0],
            spectrum.shape[1],
            target_length // 2 + 1,
            dtype=spectrum.dtype,
            device=spectrum.device,
        )
        padded[:, :, : length // 2 + 1] = spectrum
        # official code: the paper gives no scale; the code multiplies by
        # length / target_length (the paper calls the step lossless).
        upsampled = torch.fft.irfft(padded, dim=2) * (length / target_length)
        return upsampled.transpose(1, 2)


class _ValueEmbedding(nn.Module):
    """`[rows, length, 1]` to `[rows, length, d_model]`, then dropout."""

    def __init__(self, *, d_model: int, dropout: float, convolutional: bool) -> None:
        super().__init__()
        self.convolutional = convolutional
        # paper vs code: the paper embeds each level with a Linear layer (eq. 2); the
        # official code uses a kernel-3 circular Conv1d token embedding without bias
        # (`TokenEmbedding`, kaiming-normal fan_in, leaky_relu).
        if convolutional:
            self.layer: nn.Module = nn.Conv1d(
                1,
                d_model,
                kernel_size=3,
                padding=1,
                padding_mode="circular",
                bias=False,
            )
            nn.init.kaiming_normal_(
                self.layer.weight, mode="fan_in", nonlinearity="leaky_relu"
            )
        else:
            self.layer = nn.Linear(1, d_model)
        # official code: `DataEmbedding_wo_pos` applies dropout (paper silent).
        self.dropout = nn.Dropout(dropout)

    def forward(self, *, features: Tensor) -> Tensor:
        if self.convolutional:
            return self.dropout(self.layer(features.transpose(1, 2)).transpose(1, 2))
        return self.dropout(self.layer(features))


class _FrequencyDecomposition(nn.Module):
    """Levels `[x_1, ..., x_k]` (highest first) to bands `[f_1, ..., f_{k-1}, x_k]`.

    `f_i = x_i - _FrequencyUpsampling(x_{i+1})`; the lowest level is its own band."""

    def forward(self, *, levels: list[Tensor]) -> list[Tensor]:
        bands = [
            levels[index]
            - _FrequencyUpsampling.apply(
                features=levels[index + 1],
                length=levels[index + 1].shape[1],
                target_length=levels[index].shape[1],
            )
            for index in range(len(levels) - 1)
        ]
        return [*bands, levels[-1]]


class _MultiOrderKAN(nn.Module):
    """`f_hat = KAN(f, order) + DepthwiseConv(f)` on `[rows, length, d_model]`.

    Paper eq. 6-9."""

    # official code: the paper does not give the kernel; `BasicConv(kernel_size=3)`.
    KERNEL = 3

    def __init__(self, *, d_model: int, order: int, squashes: int) -> None:
        super().__init__()
        self.kan = _ChebyshevKAN(
            input_size=d_model, output_size=d_model, order=order, squashes=squashes
        )
        # official code: stride 1, padding kernel // 2, no bias (paper silent).
        self.convolution = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=self.KERNEL,
            padding=self.KERNEL // 2,
            groups=d_model,
            bias=False,
        )

    def forward(self, *, features: Tensor) -> Tensor:
        temporal = self.convolution(features.transpose(-1, -2)).transpose(-1, -2)
        return self.kan(features=features) + temporal


class _FrequencyMixing(nn.Module):
    """Learn each band with an M-KAN of order `b + k - i`.
    Rebuild levels from the lowest up with `x_i = _FrequencyUpsampling(x_{i+1}) + f_hat_i`."""

    def __init__(
        self, *, d_model: int, levels: int, lowest_order: int, squashes: int
    ) -> None:
        super().__init__()
        # Band i (1 = highest frequency) uses order b + k - i, so index 0 here (the
        # highest band) has the highest order and the lowest level has order b.
        self.blocks = nn.ModuleList(
            _MultiOrderKAN(
                d_model=d_model,
                order=lowest_order + levels - 1 - index,
                squashes=squashes,
            )
            for index in range(levels)
        )

    def forward(self, *, bands: list[Tensor]) -> list[Tensor]:
        mixed = [self.blocks[-1](features=bands[-1])]
        for index in range(len(bands) - 2, -1, -1):
            lower = mixed[0]
            mixed.insert(
                0,
                self.blocks[index](features=bands[index])
                + _FrequencyUpsampling.apply(
                    features=lower,
                    length=lower.shape[1],
                    target_length=bands[index].shape[1],
                ),
            )
        return mixed
