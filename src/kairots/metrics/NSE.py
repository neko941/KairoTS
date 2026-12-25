"""Nash-Sutcliffe efficiency over the pooled test set: 1 - sum (t - p)^2 / sum (t - mean t)^2.

The XLinear code's `utils/metrics.py` `NSE` (Zaiwen/XLinear@8398e656), which XLinear's Table 3 reports.
Every scored position of every channel is pooled (unlike `R2`, which averages channels).
A constant target makes it undefined (NaN).
Test-only: it is for reporting."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._moments import _Moments


class NSE(_Moments):
    GROUP = "Point forecast > Relative measure"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "max"
    PHASES = ("test",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "NSE"

    def __init__(self, *, config: Config | None = None) -> None:
        self.sums: Tensor | None = None

    def compute(self) -> float:
        count, _, t, _, tt, _, error = self.moments()
        spread = tt - t * t / count
        # A constant series leaves rounding error, not an exact zero.
        return float("nan") if spread <= 1e-12 * tt else 1 - error / spread
