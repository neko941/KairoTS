"""Normalised deviation.

Error type: Percentage
Caveat: Needs a meaningful zero; series with a large scale dominate.
Error source: https://arxiv.org/abs/2203.10716 Eq. 33

It is `sum |prediction - target| / sum |target|` pooled over every series, as a fraction.
`WAPE` averages the same ratio over series instead.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Series


class ND(_Series):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "ND"

    def terms(
        self, *, prediction: Tensor, target: Tensor, **context: Tensor
    ) -> tuple[Tensor, ...]:
        return ((prediction - target).abs(), target.abs())

    def compute(self) -> float:
        _, *total = self.series()
        return float((total[0].sum() / total[1].sum()).item())
