"""Weighted absolute percentage error.

Error type: Percentage
Caveat: Needs a meaningful zero; a series of zeros makes it infinite.
Error source: https://arxiv.org/abs/2203.10716 Eq. 24

It is `sum |prediction - target| / sum |target|` of each series over its scored positions, as a fraction.
The score is the mean over series; `ND` pools every series instead.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Series


class WAPE(_Series):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "WAPE"

    def terms(
        self, *, prediction: Tensor, target: Tensor, **context: Tensor
    ) -> tuple[Tensor, ...]:
        return ((prediction - target).abs(), target.abs())

    def compute(self) -> float:
        _, *total = self.series()
        return float(((total[0] / total[1]).mean()).item())
