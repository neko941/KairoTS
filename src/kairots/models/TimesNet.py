"""Model temporal variation within and across periods.

Title: TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis
Authors: Wu et al.
Venue: International Conference on Learning Representations, 2023
DOI: none
Preprint: arXiv:2210.02186v3
Code: https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e
ID: 227
Family: Model > Convolutional
Tasks: Forecasting, Imputation, Classification, Anomaly detection
OpenReview: https://openreview.net/forum?id=ju_Uqw384Oq
Time complexity: k^2 L
Memory complexity: L
Test steps: 1

Wu et al., "TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis," ICLR 2023, arXiv:2210.02186v3, Sections 3.1-3.2 and Appendix A.
It follows the official implementation in TSLib (thuml/Time-Series-Library@4e938a1767106324dd753b2a44832bf870a0252e).

Paper to code:

- `_TimesBlock` picks the top `k` non-DC Fourier frequencies; amplitudes average over batch and hidden channels.
- The period is `p = ceil(T / f)` (Eq. 1), and the series is padded to a multiple of `p` before the 2D reshape.
  TSLib floors `T / f` and keeps the DC bin; KairoTS follows the paper (docs/explanation/notes.md).
- Shared multi-scale Inception convolutions (`_InceptionBlock`) process each view.
  Views are weighted by their normalized amplitudes and added to the residual (Eq. 2).
- `_DataEmbedding` embeds values and positions; optional `calendar_channels` embed the history marks (TSLib `x_mark_enc`, `timeF`).
- Forecasting extends the time axis and keeps the last `output_length` steps; reconstruction keeps the input length.
- Classification applies GELU, dropout, a flatten over time and hidden channels, and a class projection.
- Imputation reads `[values | observed mask | calendar]` and normalizes with the mean and spread of observed values only.

Parameters use the native PyTorch initialization unless an initialization policy is selected.
A fixed-weight comparison with TSLib is no oracle when a selected `T / f` is not an integer, since the periods differ.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.PositionalEmbedding import PositionalEmbedding
from kairots.models.base import Dropout, EmbeddingDimensions, EncoderDepth, Model


class TimesNet(Model):
    GROUP = "Convolutional"
    COVARIATES = ("calendar",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Wu et al., TimesNet: k is the selected frequency count."""

        name: str = "TimesNet"
        head: str = "Forecasting"
        reconstruct: bool = False
        input_length: int = 96
        output_length: int = 24
        input_channels: int = 7
        num_classes: int = 2
        k: int = 5
        num_inception_kernels: int = 6
        calendar_channels: int = 0

        def __post_init__(self) -> None:
            if self.calendar_channels and self.head not in (
                "Forecasting",
                "Imputation",
            ):
                raise ValueError(
                    "TimesNet calendar_channels needs the Forecasting or "
                    "Imputation head"
                )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.body = _Body(config=config)
        self.head = _HEADS[config.head](config=config)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return self.head(batch_x=batch_x, body=self.body)

    def classification(self, *, batch_x: Tensor) -> Tensor:
        return self.head(batch_x=batch_x, body=self.body)

    def imputation(self, *, batch_x: Tensor) -> Tensor:
        return self.head(batch_x=batch_x, body=self.body)


class _InceptionBlock(nn.Module):
    def __init__(
        self, *, in_channels: int, out_channels: int, num_inception_kernels: int = 6
    ) -> None:
        super().__init__()
        self.kernels = nn.ModuleList(
            nn.Conv2d(in_channels, out_channels, 2 * index + 1, padding=index)
            for index in range(num_inception_kernels)
        )
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, *, features: Tensor) -> Tensor:
        return torch.stack([kernel(features) for kernel in self.kernels], dim=-1).mean(
            dim=-1
        )


class _TokenEmbedding(nn.Module):
    def __init__(self, *, input_channels: int, d_model: int) -> None:
        super().__init__()
        self.convolution = nn.Conv1d(
            in_channels=input_channels,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        nn.init.kaiming_normal_(
            self.convolution.weight, mode="fan_in", nonlinearity="leaky_relu"
        )

    def forward(self, *, features: Tensor) -> Tensor:
        return self.convolution(features.permute(0, 2, 1)).transpose(1, 2)


class _DataEmbedding(nn.Module):
    def __init__(
        self,
        *,
        input_channels: int,
        d_model: int,
        dropout: float,
        calendar_channels: int = 0,
    ) -> None:
        super().__init__()
        self.value = _TokenEmbedding(input_channels=input_channels, d_model=d_model)
        # TSLib's timeF temporal embedding exists only when calendar marks are given.
        self.calendar = (
            nn.Linear(calendar_channels, d_model, bias=False)
            if calendar_channels
            else None
        )
        self.position = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, *, features: Tensor, marks: Tensor | None = None) -> Tensor:
        embedded = self.value(features=features) + self.position(features=features)
        if marks is not None:
            if self.calendar is None:
                raise ValueError("calendar marks need TimesNet calendar_channels > 0")
            embedded = embedded + self.calendar(marks)
        return self.dropout(embedded)


class _TimesBlock(nn.Module):
    def __init__(
        self, *, d_model: int, d_ff: int, k: int, num_inception_kernels: int
    ) -> None:
        super().__init__()
        self.k = k
        self.inception = nn.ModuleList(
            [
                _InceptionBlock(
                    in_channels=d_model,
                    out_channels=d_ff,
                    num_inception_kernels=num_inception_kernels,
                ),
                nn.GELU(),
                _InceptionBlock(
                    in_channels=d_ff,
                    out_channels=d_model,
                    num_inception_kernels=num_inception_kernels,
                ),
            ]
        )

    def forward(self, *, features: Tensor) -> Tensor:
        batch, time_length, channels = features.shape
        spectrum = torch.fft.rfft(features, dim=1)
        amplitudes = spectrum.abs().mean(dim=0).mean(dim=-1)
        if not 1 <= self.k <= time_length // 2:
            raise ValueError(
                f"k={self.k} needs 1 to {time_length // 2} positive-frequency "
                f"bins for input length {time_length}"
            )
        frequencies = torch.topk(amplitudes[1:], self.k).indices + 1
        # TimesNet Eq. 1 specifies ceil(T / frequency); the released code floors it.
        periods = (time_length + frequencies - 1) // frequencies
        weights = spectrum.abs().mean(dim=-1)[:, frequencies]
        results = []
        for index in range(self.k):
            period = int(periods[index].item())
            length = time_length
            if length % period != 0:
                length = (length // period + 1) * period
                padding = features.new_zeros((batch, length - time_length, channels))
                padded = torch.cat((features, padding), dim=1)
            else:
                padded = features
            arranged = (
                padded.reshape(batch, length // period, period, channels)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            convolved = self.inception[2](
                features=self.inception[1](self.inception[0](features=arranged))
            )
            restored = convolved.permute(0, 2, 3, 1).reshape(batch, -1, channels)
            results.append(restored[:, :time_length, :])
        stacked = torch.stack(results, dim=-1)
        weights = functional.softmax(weights, dim=1)[:, None, None, :].repeat(
            1, time_length, channels, 1
        )
        return torch.sum(stacked * weights, dim=-1) + features


class _Body(nn.Module):
    """`embed` maps `[B, T, C]` to `[B, T, d_model]`; `transform` runs the blocks."""

    def __init__(self, *, config: TimesNet.Config) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            _TimesBlock(
                d_model=config.d_model,
                d_ff=config.d_ff,
                k=config.k,
                num_inception_kernels=config.num_inception_kernels,
            )
            for _ in range(config.encoder_layers)
        )
        self.encoder_embedding = _DataEmbedding(
            input_channels=config.input_channels,
            d_model=config.d_model,
            dropout=config.dropout,
            calendar_channels=config.calendar_channels,
        )
        self.block_norm = nn.LayerNorm(config.d_model)

    def embed(self, *, batch_x: Tensor, marks: Tensor | None = None) -> Tensor:
        return self.encoder_embedding(features=batch_x, marks=marks)

    def transform(self, *, features: Tensor) -> Tensor:
        for block in self.blocks:
            features = self.block_norm(block(features=features))
        return features

    def forward(self, *, batch_x: Tensor) -> Tensor:
        return self.transform(features=self.embed(batch_x=batch_x))


class _Classification(nn.Module):
    def __init__(self, *, config: TimesNet.Config) -> None:
        super().__init__()
        self.dropout = nn.Dropout(config.dropout)
        self.projection = nn.Linear(
            config.d_model * config.input_length, config.num_classes
        )

    def forward(self, *, batch_x: Tensor, body: _Body) -> Tensor:
        activated = self.dropout(functional.gelu(body(batch_x=batch_x)))
        return self.projection(activated.flatten(start_dim=1))


class _Forecasting(nn.Module):
    def __init__(self, *, config: TimesNet.Config) -> None:
        super().__init__()
        self.output_length = config.output_length
        self.input_length = config.input_length
        self.channels = config.input_channels
        self.calendar_channels = config.calendar_channels
        # Reconstruction keeps the time axis; forecasting extends it at any length.
        self.predict_linear = (
            nn.Linear(config.input_length, config.input_length + config.output_length)
            if not config.reconstruct
            else None
        )
        self.projection = nn.Linear(config.d_model, config.input_channels, bias=True)

    def forward(self, *, batch_x: Tensor, body: _Body) -> Tensor:
        # TSLib's per-window normalization. _Imputation gets no mask, so the
        # statistics include the zeroed hidden positions (TSLib `imputation` uses
        # observed ones only).
        marks = None
        if self.calendar_channels:
            marks = batch_x[:, : self.input_length, self.channels :]
            batch_x = batch_x[:, : self.input_length, : self.channels]
        means = batch_x.mean(dim=1, keepdim=True).detach()
        centered = batch_x - means
        stdev = torch.sqrt(centered.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
        features = body.embed(batch_x=centered / stdev, marks=marks)
        if self.predict_linear is not None:
            features = self.predict_linear(features.permute(0, 2, 1)).permute(0, 2, 1)
        features = body.transform(features=features)
        forecast = self.projection(features)[:, -self.output_length :, :]
        return forecast * stdev + means


class _Imputation(nn.Module):
    def __init__(self, *, config: TimesNet.Config) -> None:
        super().__init__()
        self.channels = config.input_channels
        self.projection = nn.Linear(config.d_model, config.input_channels, bias=True)

    def forward(self, *, batch_x: Tensor, body: _Body) -> Tensor:
        values = batch_x[..., : self.channels]
        mask = batch_x[..., self.channels : 2 * self.channels]
        marks = batch_x[..., 2 * self.channels :]
        count = mask.sum(dim=1, keepdim=True)
        means = (values.sum(dim=1, keepdim=True) / count).detach()
        centered = (values - means).masked_fill(mask == 0, 0)
        stdev = torch.sqrt(
            (centered * centered).sum(dim=1, keepdim=True) / count + 1e-5
        )
        stdev = stdev.detach()
        features = body.embed(
            batch_x=centered / stdev, marks=marks if marks.shape[-1] else None
        )
        features = body.transform(features=features)
        return self.projection(features) * stdev + means


_HEADS = {
    "Forecasting": _Forecasting,
    "Classification": _Classification,
    "Imputation": _Imputation,
}
