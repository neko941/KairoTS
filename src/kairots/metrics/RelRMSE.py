"""Relative root mean squared error.

Error type: Relative measure
Caveat: Below 1 beats the benchmark. Series with a large scale dominate.
Error source: https://arxiv.org/abs/2203.10716 Eq. 43

It is the square root of the pooled mean squared error over the benchmark's.
The benchmark is the seasonal naive forecast with the source's `seasonality`, the naive forecast when that is 1.
It reads only values before the forecast starts.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Series


class RelRMSE(_Series):
    GROUP = "Point forecast > Relative measure"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "benchmark")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "RelRMSE"

    def terms(
        self,
        *,
        prediction: Tensor,
        target: Tensor,
        benchmark: Tensor,
        **context: Tensor,
    ) -> tuple[Tensor, ...]:
        return ((prediction - target) ** 2, (benchmark - target) ** 2)

    def compute(self) -> float:
        _, *total = self.series()
        return float(((total[0].sum() / total[1].sum()).sqrt()).item())
