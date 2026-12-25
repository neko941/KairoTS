"""Root median squared percentage error.

Error type: Percentage
Symmetry: Asymmetric; exchanging forecast and target changes it.
Caveat: Needs a meaningful zero; a zero target makes it infinite.
Error source: https://arxiv.org/abs/2203.10716 Eq. 19

It is the square root of the median squared percentage error, in percent.
A non-finite target marks an unscored position."""

import math
from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Median


class RMdSPE(_Median):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Median.Config):
        name: str = "RMdSPE"

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        return (100 * (prediction - target) / target) ** 2

    def compute(self) -> float:
        return math.sqrt(super().compute())
