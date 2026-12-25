"""Symmetric weighted absolute percentage error.

Error type: Percentage
Symmetry: Exchanging forecast and target does not change it.
Caveat: Needs a meaningful zero.
Error source: https://arxiv.org/abs/2203.10716 Eq. 25

It is `sum |prediction - target| / sum (|target| + |prediction|)` of each series, as a fraction.
The score is the mean over series.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Series


class SWAPE(_Series):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "SWAPE"

    def terms(
        self, *, prediction: Tensor, target: Tensor, **context: Tensor
    ) -> tuple[Tensor, ...]:
        return ((prediction - target).abs(), target.abs() + prediction.abs())

    def compute(self) -> float:
        _, *total = self.series()
        return float(((total[0] / total[1]).mean()).item())
