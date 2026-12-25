"""Root relative squared error.

Error type: Relative measure
Caveat: Below 1 beats the mean of the scored targets, a benchmark that no forecaster could know in advance.
Error source: https://arxiv.org/abs/2203.10716 Eq. 44

It is `sqrt(sum (target - prediction)^2 / sum (target - mean target)^2)` pooled over every series, so `RSE^2 = 1 - NSE`.
A constant target makes it undefined (NaN).
A non-finite target marks an unscored position."""

import math
from dataclasses import dataclass

from kairots.metrics.NSE import NSE


class RSE(NSE):
    GROUP = "Point forecast > Relative measure"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(NSE.Config):
        name: str = "RSE"

    def compute(self) -> float:
        # Rounding can put a perfect forecast's NSE just above 1; NaN stays NaN in this order.
        return math.sqrt(max(1 - super().compute(), 0.0))
