"""Root mean squared scaled error.

Error type: Scaled
Symmetry: Symmetric; over- and under-forecasts count the same.
Optimal for: Mean
Caveat: Below 1 beats the in-sample naive benchmark. Long horizons over a one-step benchmark give values far above 1.
Error source: https://arxiv.org/abs/2203.10716 Eqs. 49-50

It is the root mean of each squared error over the history's mean squared seasonal difference.
Seasonality 1 gives the one-step naive scale that the paper prints.
A zero scale counts as 1.
The score pools every series; `M5WRMSSE` weighs the RMSSE of each series in a hierarchy.
A non-finite target marks an unscored position."""

import math
from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Mean


class RMSSE(_Mean):
    GROUP = "Point forecast > Scaled"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "seasonal_squared_scale")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "RMSSE"

    def terms(
        self,
        *,
        prediction: Tensor,
        target: Tensor,
        seasonal_squared_scale: Tensor,
        **context: Tensor,
    ) -> Tensor:
        return (prediction - target) ** 2 / seasonal_squared_scale.where(
            seasonal_squared_scale != 0, 1.0
        )

    def compute(self) -> float:
        return math.sqrt(super().compute())
