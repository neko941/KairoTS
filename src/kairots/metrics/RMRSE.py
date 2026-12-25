"""Root mean relative squared error.

Error type: Relative error
Caveat: A zero benchmark error makes it infinite, which is common on series with repeated values.
Error source: https://arxiv.org/abs/2203.10716 Eq. 38

It is the root mean square of each position's error over the benchmark's error at the same position.
The benchmark is the seasonal naive forecast with the source's `seasonality`, the naive forecast when that is 1.
It reads only values before the forecast starts.
A non-finite target marks an unscored position."""

import math
from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Mean


class RMRSE(_Mean):
    GROUP = "Point forecast > Relative error"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "benchmark")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "RMRSE"

    def terms(
        self,
        *,
        prediction: Tensor,
        target: Tensor,
        benchmark: Tensor,
        **context: Tensor,
    ) -> Tensor:
        return ((prediction - target) / (benchmark - target)) ** 2

    def compute(self) -> float:
        return math.sqrt(super().compute())
