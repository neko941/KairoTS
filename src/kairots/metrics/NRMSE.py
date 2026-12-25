"""Normalised root mean squared error.

Error type: Percentage
Caveat: Needs a meaningful zero; series with a large scale dominate.
Error source: https://arxiv.org/abs/2203.10716 Eq. 34

It is the pooled root mean squared error over the pooled mean absolute target.
Other papers divide by the range or the deviation of the target instead.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Series


class NRMSE(_Series):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "NRMSE"

    def terms(
        self, *, prediction: Tensor, target: Tensor, **context: Tensor
    ) -> tuple[Tensor, ...]:
        return ((prediction - target) ** 2, target.abs())

    def compute(self) -> float:
        count, *total = self.series()
        return float(
            (
                (total[0].sum() / count.sum()).sqrt() / (total[1].sum() / count.sum())
            ).item()
        )
