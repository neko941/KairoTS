"""Weighted root mean squared percentage error.

Error type: Percentage
Caveat: Not scale-free: the numerator is squared and the denominator is not.
Error source: https://arxiv.org/abs/2203.10716 Eq. 26

It is `sqrt(sum (prediction - target)^2 / sum |target|)` of each series, as the paper prints it.
The score is the mean over series.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Series


class WRMSPE(_Series):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "WRMSPE"

    def terms(
        self, *, prediction: Tensor, target: Tensor, **context: Tensor
    ) -> tuple[Tensor, ...]:
        return ((prediction - target) ** 2, target.abs())

    def compute(self) -> float:
        _, *total = self.series()
        return float(((total[0] / total[1]).sqrt().mean()).item())
