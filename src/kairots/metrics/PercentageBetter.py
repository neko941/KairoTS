"""Percentage better, how often the model beats the benchmark.

Error type: Counting
Caveat: Says how often the model wins, not by how much.
Error source: https://arxiv.org/abs/2203.10716 Eq. 51

It is the percentage of forecasts whose absolute error is below the benchmark's.
`unit` sets what one forecast is: a `step`, or a `window`, which compares the mean absolute errors of a channel's whole horizon.
Ties do not count as better.
The benchmark is the seasonal naive forecast with the source's `seasonality`, the naive forecast when that is 1.
It reads only values before the forecast starts.
A non-finite target marks an unscored position."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from kairots.limits import check
from kairots.metrics._point import _Mean


class PercentageBetter(_Mean):
    GROUP = "Point forecast > Counting"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "benchmark")
    DIRECTION = "max"

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "PercentageBetter"
        unit: Literal["step", "window"] = "step"

        def __post_init__(self) -> None:
            check(self)

    config: Config

    def terms(
        self,
        *,
        prediction: Tensor,
        target: Tensor,
        benchmark: Tensor,
        **context: Tensor,
    ) -> Tensor:
        return 100.0 * ((prediction - target).abs() < (benchmark - target).abs())

    def update(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> None:
        if self.config.unit == "window":
            benchmark = context["benchmark"].to(target.device)
            scored = target.isfinite() & benchmark.isfinite()
            errors = [
                (value - target).double().abs().where(scored, 0.0).sum(1, keepdim=True)
                / scored.sum(1, keepdim=True)
                for value in (prediction, benchmark)
            ]
            # The two errors become a forecast and a benchmark of 0; no scored step gives NaN.
            prediction, context = errors[0], {"benchmark": errors[1]}
            target = torch.zeros_like(prediction)
        super().update(prediction=prediction, target=target, **context)
