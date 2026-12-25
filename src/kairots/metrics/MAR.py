"""Absolute rate error.

Error type: Rate-based
Caveat: Compare it only between runs that score the same windows. It suits stock control, not accuracy per step.
Error source: https://arxiv.org/abs/2203.10716 Eq. 59

It is the sum of absolute rate errors.
The rate error is the forecast less the mean of every value up to and including the forecast step, history included.
The paper sums it, so the score grows with the number of scored positions.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Series


class MAR(_Series):
    GROUP = "Point forecast > Rate-based"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "running_mean")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "MAR"

    def terms(
        self,
        *,
        prediction: Tensor,
        target: Tensor,
        running_mean: Tensor,
        **context: Tensor,
    ) -> tuple[Tensor, ...]:
        return ((prediction - running_mean).abs(),)

    def compute(self) -> float:
        _, *total = self.series()
        return float((total[0].sum()).item())
