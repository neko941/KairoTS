"""Root mean squared error.

Error type: Scale-dependent
Optimal for: Mean
Caveat: Only meaningful when every series has the same scale.
Error source: https://arxiv.org/abs/2203.10716 Eq. 10

It is the square root of the pooled mean squared error, not a mean of per-batch or per-client roots.
A non-finite target marks an unscored position."""

import math
from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Mean


class RMSE(_Mean):
    GROUP = "Point forecast > Scale-dependent"
    ROLES = ("metric",)
    TASKS = (
        "Forecasting",
        "Imputation",
        "MaskedImputation",
        "MaskedPatches",
        "Reconstruction",
    )
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "RMSE"

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        return (prediction - target) ** 2

    def compute(self) -> float:
        return math.sqrt(super().compute())
