"""Kling-Gupta efficiency over the pooled test set: 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2).

The XLinear code's `utils/metrics.py` `KGE` (Zaiwen/XLinear@8398e656), which XLinear's Table 3 reports.
`r` is the Pearson correlation of the flattened predictions and targets.
`alpha` is the ratio of their population standard deviations (prediction over target).
`beta` is the ratio of their means.
A constant prediction or target, or a zero target mean, makes it undefined (NaN).
Test-only: it is for reporting."""

import math
from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._moments import _Moments


class KGE(_Moments):
    GROUP = "Point forecast > Correlation"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "max"
    PHASES = ("test",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "KGE"

    def __init__(self, *, config: Config | None = None) -> None:
        self.sums: Tensor | None = None

    def compute(self) -> float:
        count, p, t, pp, tt, pt, _ = self.moments()
        mean_p, mean_t = p / count, t / count
        var_p, var_t = pp / count - mean_p**2, tt / count - mean_t**2
        # A constant series leaves rounding error, not an exact zero.
        constant = var_p <= 1e-12 * pp / count or var_t <= 1e-12 * tt / count
        if constant or mean_t == 0:
            return float("nan")
        r = (pt / count - mean_p * mean_t) / math.sqrt(var_p * var_t)
        alpha = math.sqrt(var_p / var_t)
        beta = mean_p / mean_t
        return 1 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
