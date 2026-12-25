"""Normalised weighted root mean squared logarithmic error.

Error type: Transformation
Symmetry: Symmetric; exchanging forecast and target does not change it.
Optimal for: Geometric mean
Caveat: Needs values above -1, so not standardized data.
Error source: https://arxiv.org/abs/2203.10716 Eq. 56

It is `RMSLE` with a weight per position, over the sum of the weights.
`weights` holds one weight per channel, or one per step with `weights_over` set to `horizon`; empty weighs every position 1.
Weights by calendar date, such as holidays, are not available.
A non-finite target marks an unscored position."""

from dataclasses import dataclass
from typing import Literal

from torch import Tensor

from kairots.limits import check
from kairots.metrics._point import _Series, weights


class NWRMSLE(_Series):
    GROUP = "Point forecast > Transformation"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "NWRMSLE"
        weights: tuple[float, ...] = ()
        weights_over: Literal["channels", "horizon"] = "channels"

        def __post_init__(self) -> None:
            check(self)

    config: Config

    def terms(
        self, *, prediction: Tensor, target: Tensor, weight: Tensor, **context: Tensor
    ) -> tuple[Tensor, ...]:
        return (weight * (target.log1p() - prediction.log1p()) ** 2, weight)

    def update(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> None:
        weight = weights(config=self.config, target=target)
        super().update(prediction=prediction, target=target, weight=weight, **context)

    def compute(self) -> float:
        _, *total = self.series()
        return float(((total[0].sum() / total[1].sum()).sqrt()).item())
