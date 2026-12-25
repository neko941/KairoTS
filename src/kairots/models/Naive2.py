"""Naive2, the M4 competition's seasonally adjusted naive benchmark and the reference of its OWA.

Title: The M4 Competition: 100,000 time series and 61 forecasting methods
Authors: Makridakis et al.
Venue: International Journal of Forecasting, 2020
DOI: 10.1016/j.ijforecast.2019.04.014
Preprint: none
Code: https://github.com/Mcompetitions/M4-methods/tree/6c1067e5a57161249b17289a565178dc7a3fb3ca
ID: 2303
Family: Model > Statistical > Benchmark
Tasks: Forecasting

This follows `Benchmarks and Evaluation.R` at the pinned revision (functions `SeasonalityTest` and `Benchmarks`).
A series is seasonal when its period `seasonality` is above 1, it has at least three periods, and its lag-`seasonality` autocorrelation clears the 90% limit.
The limit is 1.645 / sqrt(n) * sqrt(1 + 2 * (sum of the squared autocorrelations at lags 1 to seasonality - 1)).
As in R's `acf`, lags above floor(10 * log10(n)) are not computed, so such a series counts as non-seasonal.
A seasonal series is divided by the seasonal figure of R's multiplicative `decompose` (centred moving average, per-position means, normalized to mean 1).
The last adjusted value is repeated, then multiplied by the figure of the last period, cycled over the horizon.
A non-seasonal series gets the last value repeated (`naive`).

Each series and channel is read from its finite values only.
The model needs a series' whole history, so the M4 configs pad inputs on the left (`TestFold.pad_input`) and the view fills the padding with NaN.
It has no parameters, so select it with the `Stateless` learner.
"""

import math
from dataclasses import dataclass
from typing import Annotated

import numpy as np
import torch
from torch import Tensor

from kairots.limits import Range, check
from kairots.models.base import Model

# 90% one-sided normal quantile used by the reference seasonality test.
CRITICAL = 1.645


class Naive2(Model):
    GROUP = "Statistical > Benchmark"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "Naive2"
        head: str = "Forecasting"
        output_length: Annotated[int, Range(low=1)] = 18
        # Seasonal period; the source fills it (M4: 1, 4, 12, 1, 1, 24) and a different value is refused.
        seasonality: Annotated[int, Range(low=1)] = 12

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.output_length = config.output_length
        self.seasonality = config.seasonality

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        history = batch_x.detach().double().cpu().numpy()
        forecast = np.empty(
            (history.shape[0], self.output_length, history.shape[2]), dtype=np.float64
        )
        for row in range(history.shape[0]):
            for channel in range(history.shape[2]):
                series = history[row, :, channel]
                forecast[row, :, channel] = self.series(
                    values=series[np.isfinite(series)]
                )
        return torch.from_numpy(forecast).to(dtype=batch_x.dtype, device=batch_x.device)

    def series(self, *, values: np.ndarray) -> np.ndarray:
        """Forecast one series from its whole history."""
        if values.size == 0:
            raise ValueError("Naive2 needs at least one observed value")
        if not seasonal(values=values, period=self.seasonality):
            return np.full(self.output_length, values[-1])
        figure = seasonal_figure(values=values, period=self.seasonality)
        length = values.size
        index = np.arange(length) % self.seasonality
        adjusted = values / figure[index]
        last = figure[(np.arange(length - self.seasonality, length)) % self.seasonality]
        cycle = np.resize(last, self.output_length)
        return adjusted[-1] * cycle


def autocorrelation(*, values: np.ndarray, lag: int) -> float:
    """R's `acf` at one lag: lagged products over the full sum of squares."""
    centred = values - values.mean()
    denominator = float(np.dot(centred, centred))
    if denominator == 0:
        return math.nan
    return float(np.dot(centred[lag:], centred[:-lag])) / denominator


def seasonal(*, values: np.ndarray, period: int) -> bool:
    """The reference `SeasonalityTest`; NaN or uncomputed lags count as non-seasonal."""
    length = values.size
    if period <= 1 or length < 3 * period:
        return False
    if period > min(math.floor(10 * math.log10(length)), length - 1):
        return False
    correlations = [
        autocorrelation(values=values, lag=lag) for lag in range(1, period + 1)
    ]
    if any(math.isnan(value) for value in correlations):
        return False
    squares = sum(value**2 for value in correlations[:-1])
    limit = CRITICAL / math.sqrt(length) * math.sqrt(1 + 2 * squares)
    return abs(correlations[-1]) > limit


def seasonal_figure(*, values: np.ndarray, period: int) -> np.ndarray:
    """R's multiplicative `decompose` figure, one factor per position in the period."""
    if period % 2:
        weights = np.full(period, 1 / period)
    else:
        weights = np.concatenate(([0.5], np.ones(period - 1), [0.5])) / period
    half = weights.size // 2
    trend = np.full(values.size, np.nan)
    for centre in range(half, values.size - half):
        trend[centre] = float(
            np.dot(weights, values[centre - half : centre + half + 1])
        )
    ratio = values / trend
    figure = np.array(
        [np.nanmean(ratio[position::period]) for position in range(period)]
    )
    return figure / figure.mean()
