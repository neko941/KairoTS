"""Geometric mean relative absolute error.

Error type: Relative error
Caveat: A zero benchmark error makes it infinite, which is common on series with repeated values. A single near-zero error can make a model look best, whatever its other errors are.
Error source: https://arxiv.org/abs/2203.10716 Eqs. 39-40

It is the geometric mean of each position's absolute error over the benchmark's error at the same position.
The relative geometric root mean squared error (RGRMSE) is the same number, as the paper states.
The benchmark is the seasonal naive forecast with the source's `seasonality`, the naive forecast when that is 1.
It reads only values before the forecast starts.
A non-finite target marks an unscored position."""

import math
from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Mean


class GMRAE(_Mean):
    GROUP = "Point forecast > Relative error"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "benchmark")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "GMRAE"

    def terms(
        self,
        *,
        prediction: Tensor,
        target: Tensor,
        benchmark: Tensor,
        **context: Tensor,
    ) -> Tensor:
        return ((prediction - target) / (benchmark - target)).abs().log()

    def compute(self) -> float:
        return math.exp(super().compute())
