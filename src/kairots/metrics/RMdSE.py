"""Root median squared error.

Error type: Scale-dependent
Caveat: Only meaningful when every series has the same scale.
Error source: https://arxiv.org/abs/2203.10716 Eq. 11

It is the square root of the median squared error.
With an odd number of positions it equals `MdAE`.
A non-finite target marks an unscored position."""

import math
from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Median


class RMdSE(_Median):
    GROUP = "Point forecast > Scale-dependent"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Median.Config):
        name: str = "RMdSE"

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        return (prediction - target) ** 2

    def compute(self) -> float:
        return math.sqrt(super().compute())
