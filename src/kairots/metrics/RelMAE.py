"""Relative mean absolute error.

Error type: Relative measure
Caveat: Below 1 beats the benchmark. Series with a large scale dominate.
Error source: https://arxiv.org/abs/2203.10716 Eq. 41

It is the pooled mean absolute error over the benchmark's.
The benchmark is the seasonal naive forecast with the source's `seasonality`, the naive forecast when that is 1.
It reads only values before the forecast starts.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Series


class RelMAE(_Series):
    GROUP = "Point forecast > Relative measure"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "benchmark")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "RelMAE"

    def terms(
        self,
        *,
        prediction: Tensor,
        target: Tensor,
        benchmark: Tensor,
        **context: Tensor,
    ) -> tuple[Tensor, ...]:
        return ((prediction - target).abs(), (benchmark - target).abs())

    def compute(self) -> float:
        _, *total = self.series()
        return float((total[0].sum() / total[1].sum()).item())
