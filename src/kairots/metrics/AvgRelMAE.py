"""Average relative mean absolute error.

Error type: Relative measure
Caveat: Below 1 beats the benchmark. One series with a near-zero error can dominate.
Error source: https://arxiv.org/abs/2203.10716 Eq. 45

It is the geometric mean over series of each series' mean absolute error over the benchmark's.
A series weighs as much as its number of scored positions.
The benchmark is the seasonal naive forecast with the source's `seasonality`, the naive forecast when that is 1.
It reads only values before the forecast starts.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Series


class AvgRelMAE(_Series):
    GROUP = "Point forecast > Relative measure"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "benchmark")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "AvgRelMAE"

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
        count, *total = self.series()
        return float(
            (((count * (total[0] / total[1]).log()).sum() / count.sum()).exp()).item()
        )
