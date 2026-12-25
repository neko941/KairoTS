"""Root mean squared logarithmic error.

Error type: Transformation
Symmetry: Symmetric; exchanging forecast and target does not change it.
Optimal for: Geometric mean
Caveat: Needs values above -1, so not standardized data.
Error source: https://arxiv.org/abs/2203.10716 Eq. 55

It is the root mean square of `ln(target + 1) - ln(prediction + 1)`.
The paper prints the log error without its square, which its name and Eq. 56 both have.
A non-finite target marks an unscored position."""

import math
from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Mean


class RMSLE(_Mean):
    GROUP = "Point forecast > Transformation"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "RMSLE"

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        return (target.log1p() - prediction.log1p()) ** 2

    def compute(self) -> float:
        return math.sqrt(super().compute())
