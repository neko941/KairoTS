"""Mix decomposed seasonal and trend signals across time scales.

Title: TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting
Authors: Wang et al.
Venue: International Conference on Learning Representations, 2024
DOI: none
Preprint: arXiv:2405.14616v1
Code: https://github.com/kwuking/TimeMixer/tree/e24610583b36fdd8c76cc17a8df4e65759a5f460
ID: 3988
Family: Model > MLP
Tasks: Forecasting
OpenReview: https://openreview.net/forum?id=7oLshfEIC2

The paper is published; its defaults are the reference scripts' (three down-samplings by 2, d_model 16, d_ff 32, two blocks).

- Multiscale series: the history and `down_sampling_layers` down-sampled copies (`avg`, `max` or `conv` with window `down_sampling_window`).
  Calendar marks are sub-sampled by striding.
- Each scale is normalized by its own RevIN (affine, detached statistics); `use_normalization` false skips it.
- `channel_independence`: every channel is a univariate series (the default).
  Otherwise channels are embedded together and the series are split into seasonal and trend parts first.
- Embedding: token convolution plus calendar, no positions (`layers/DataEmbedding.py`).
- Past Decomposable Mixing blocks decompose each scale (`moving_average` or `dft` top-`top_k`).
  They mix seasons bottom-up and trends top-down with two-layer MLPs over time, then recombine them.
- Future Multipredictor Mixing: one linear time projection per scale and a channel projection.
  The scales are then summed and denormalized with the finest scale's statistics.
  `future_calendar` adds the embedded calendar of the horizon before the channel projection (channel-independent mode only, as in the reference).

Reference behaviours kept for parity:

- With channel independence, calendar marks are tiled over channels by `repeat`.
  With more than one sample per batch, this pairs series with marks of other samples.
- The `dft` decomposition zeroes the first sample's spectrum (`freq[0] = 0`) and keeps entries above the batch-wide k-th largest amplitude.

Difference: the `conv` down-sampling is a registered, trained layer; the reference builds a new random convolution on every call.
"""

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.DataEmbedding import DataEmbedding, validate_calendar
from kairots.layers.RevIN import RevIN
from kairots.layers.SeriesDecomposition import decompose
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
    Sliceable,
)


class TimeMixer(Model, Sliceable):
    GROUP = "MLP"
    TASKS = ("Forecasting",)
    COVARIATES = ("calendar",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model/d_ff; Wang et al.: scales, decomposition and mixing."""

        name: str = "TimeMixer"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 96
        input_channels: int = 7
        calendar_channels: int = 0
        calendar_embedding: Literal["timeF", "fixed", "learned"] = "timeF"
        future_calendar: bool = False
        d_model: int = 16
        d_ff: int = 32
        encoder_layers: int = 2
        dropout: float = 0.1
        channel_independence: bool = True
        decomposition_method: Literal["moving_average", "dft"] = "moving_average"
        moving_average: int = 25
        top_k: int = 5
        use_normalization: bool = True
        down_sampling_layers: int = 3
        down_sampling_window: int = 2
        down_sampling_method: Literal["avg", "max", "conv"] = "avg"

        def __post_init__(self) -> None:
            if (
                self.input_length
                // self.down_sampling_window**self.down_sampling_layers
                < 1
            ):
                raise ValueError(
                    "TimeMixer input_length is too short for its down-sampling"
                )
            if self.down_sampling_layers < 1 or self.down_sampling_window < 1:
                raise ValueError(
                    "TimeMixer needs at least one down-sampling layer and a positive window"
                )
            if self.moving_average < 1 or self.moving_average % 2 == 0:
                raise ValueError("TimeMixer moving_average must be odd")
            if self.decomposition_method not in ("moving_average", "dft"):
                raise ValueError(
                    "TimeMixer decomposition_method is moving_average or dft"
                )
            if self.down_sampling_method not in ("avg", "max", "conv"):
                raise ValueError("TimeMixer down_sampling_method is avg, max or conv")
            if self.calendar_embedding not in ("timeF", "fixed", "learned"):
                raise ValueError(
                    "TimeMixer calendar_embedding is timeF, fixed or learned"
                )
            if self.future_calendar and not self.calendar_channels:
                raise ValueError("TimeMixer future_calendar needs calendar features")

    @staticmethod
    def validate(*, experiment: Any) -> None:
        validate_calendar(
            experiment=experiment, embedding=experiment.model.calendar_embedding
        )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        channels = config.input_channels
        lengths = [
            config.input_length // config.down_sampling_window**index
            for index in range(config.down_sampling_layers + 1)
        ]
        self.normalizers = nn.ModuleList(
            RevIN(input_channels=channels, affine=True, detach_scale=True)
            for _ in lengths
        )
        self.down_sampler = None
        if config.down_sampling_method == "conv":
            self.down_sampler = nn.Conv1d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                stride=config.down_sampling_window,
                padding_mode="circular",
                bias=False,
            )
        independent = config.channel_independence
        self.embedding = DataEmbedding(
            input_channels=1 if independent else channels,
            d_model=config.d_model,
            dropout=config.dropout,
            calendar_channels=config.calendar_channels,
            calendar_embedding=config.calendar_embedding,
            positional=False,
        )
        self.blocks = nn.ModuleList(
            _Mixing(config=config, lengths=lengths)
            for _ in range(config.encoder_layers)
        )
        self.predictors = nn.ModuleList(
            nn.Linear(length, config.output_length) for length in lengths
        )
        self.projection = nn.Linear(config.d_model, 1 if independent else channels)
        if not independent:
            self.residuals = nn.ModuleList(
                nn.Linear(length, length) for length in lengths
            )
            self.regressions = nn.ModuleList(
                nn.Linear(length, config.output_length) for length in lengths
            )

    def _down_sample(self, history: Tensor) -> Tensor:  # positional: one tensor.
        window = self.config.down_sampling_window
        if self.down_sampler is not None:
            return self.down_sampler(history)
        if self.config.down_sampling_method == "max":
            return functional.max_pool1d(history, window)
        return functional.avg_pool1d(history, window)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        length, channels = config.input_length, config.input_channels
        history = batch_x[:, :length, :channels]
        marks = batch_x[:, :length, channels:] if config.calendar_channels else None
        batch = history.shape[0]
        scales, scale_marks = [history], [marks]
        current = history.transpose(1, 2)
        for _ in range(config.down_sampling_layers):
            current = self._down_sample(current)
            scales.append(current.transpose(1, 2))
            previous = scale_marks[-1]
            scale_marks.append(
                None
                if previous is None
                else previous[:, :: config.down_sampling_window]
            )
        series, input_marks = [], []
        for index, (scale, mark) in enumerate(zip(scales, scale_marks)):
            if config.use_normalization:
                scale = self.normalizers[index](features=scale, mode="norm")
            if config.channel_independence:
                steps = scale.shape[1]
                scale = scale.transpose(1, 2).reshape(batch * channels, steps, 1)
                # Reference tiling: sample order differs from the series order.
                mark = None if mark is None else mark.repeat(channels, 1, 1)
            series.append(scale)
            input_marks.append(mark)
        trends: list[Tensor] = []
        if not config.channel_independence:
            parts = [
                decompose(features=scale, kernel=config.moving_average)
                for scale in series
            ]
            series = [seasonal for seasonal, _ in parts]
            trends = [trend for _, trend in parts]
        encoded = [
            self.embedding(features=scale, marks=mark)
            for scale, mark in zip(series, input_marks)
        ]
        for block in self.blocks:
            encoded = block(encoded)
        future = None
        if config.future_calendar and config.channel_independence:
            future_marks = batch_x[:, length:, channels:].repeat(channels, 1, 1)
            future = self.embedding.calendar(marks=future_marks)
        outputs = []
        for index, hidden in enumerate(encoded):
            output = self.predictors[index](hidden.transpose(1, 2)).transpose(1, 2)
            if config.channel_independence:
                if future is not None:
                    output = output + future
                output = self.projection(output)
                output = output.reshape(batch, channels, -1).transpose(1, 2)
            else:
                residual = self.residuals[index](trends[index].transpose(1, 2))
                output = self.projection(output) + self.regressions[index](
                    residual
                ).transpose(1, 2)
            outputs.append(output)
        output = torch.stack(outputs, dim=-1).sum(dim=-1)
        if config.use_normalization:
            output = self.normalizers[0](features=output, mode="denorm")
        return output


def _mlp(*, source: int, hidden: int, target: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(source, hidden), nn.GELU(), nn.Linear(hidden, target)
    )


def _dft_decompose(*, features: Tensor, top_k: int) -> tuple[Tensor, Tensor]:
    """Reference `DFT_series_decomp`, including its batch-wide threshold."""
    spectrum = torch.fft.rfft(features)
    amplitude = spectrum.abs()
    amplitude[0] = 0
    threshold = torch.topk(amplitude, top_k)[0].min()
    spectrum[amplitude <= threshold] = 0
    seasonal = torch.fft.irfft(spectrum, n=features.shape[-1])
    return seasonal, features - seasonal


class _Mixing(nn.Module):
    """Reference `PastDecomposableMixing`."""

    def __init__(self, *, config: TimeMixer.Config, lengths: list[int]) -> None:
        super().__init__()
        self.config = config
        width, hidden = config.d_model, config.d_ff
        self.cross = None
        if not config.channel_independence:
            self.cross = _mlp(source=width, hidden=hidden, target=width)
        self.season = nn.ModuleList(
            _mlp(source=high, hidden=low, target=low)
            for high, low in zip(lengths, lengths[1:])
        )
        self.trend = nn.ModuleList(
            _mlp(source=low, hidden=high, target=high)
            for high, low in reversed(list(zip(lengths, lengths[1:])))
        )
        self.output = _mlp(source=width, hidden=hidden, target=width)

    def forward(  # positional: nn.Module call.
        self, scales: list[Tensor]
    ) -> list[Tensor]:
        config = self.config
        seasons, trends = [], []
        for scale in scales:
            if config.decomposition_method == "dft":
                season, trend = _dft_decompose(features=scale, top_k=config.top_k)
            else:
                season, trend = decompose(features=scale, kernel=config.moving_average)
            if self.cross is not None:
                season, trend = self.cross(season), self.cross(trend)
            seasons.append(season.transpose(1, 2))
            trends.append(trend.transpose(1, 2))
        # Seasons bottom-up (fine to coarse), trends top-down (coarse to fine).
        mixed_seasons = [seasons[0]]
        for index, layer in enumerate(self.season):
            mixed_seasons.append(seasons[index + 1] + layer(mixed_seasons[-1]))
        reverse = trends[::-1]
        mixed_trends = [reverse[0]]
        for index, layer in enumerate(self.trend):
            mixed_trends.append(reverse[index + 1] + layer(mixed_trends[-1]))
        mixed_trends.reverse()
        outputs = []
        for scale, season, trend in zip(scales, mixed_seasons, mixed_trends):
            output = (season + trend).transpose(1, 2)
            if config.channel_independence:
                output = scale + self.output(output)
            outputs.append(output[:, : scale.shape[1]])
        return outputs
