"""Relative total absolute error.

Error type: Percentage
Caveat: The constant depends on the scale of the series.
Error source: https://arxiv.org/abs/2203.10716 Eq. 27

It is a series' mean absolute error over its mean absolute target, which counts as at least `regularisation`.
The score is the mean over series.
The paper gives no value for the constant; at 0 the score equals `WAPE`.
A non-finite target marks an unscored position."""

from dataclasses import dataclass
from typing import Annotated

from torch import Tensor

from kairots.limits import Range, check
from kairots.metrics._point import _Series


class RTAE(_Series):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "RTAE"
        regularisation: Annotated[float, Range(low=0)] = 0.0

        def __post_init__(self) -> None:
            check(self)

    config: Config

    def terms(
        self, *, prediction: Tensor, target: Tensor, **context: Tensor
    ) -> tuple[Tensor, ...]:
        return ((prediction - target).abs(), target.abs())

    def compute(self) -> float:
        count, *total = self.series()
        return float(
            (
                (
                    total[0]
                    / count
                    / (total[1] / count).clamp(min=self.config.regularisation)
                ).mean()
            ).item()
        )
