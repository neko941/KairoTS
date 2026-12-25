"""Weighted mean absolute error.

Error type: Scale-dependent
Caveat: A series with a large scale still counts more than a small one of the same weight.
Error source: https://arxiv.org/abs/2203.10716 Eq. 60

It is the weighted sum of absolute errors over the sum of the weights.
`weights` holds one weight per channel, or one per step with `weights_over` set to `horizon`; empty weighs every position 1.
Weights by calendar date, such as holidays, are not available.
A non-finite target marks an unscored position."""

from dataclasses import dataclass
from typing import Literal

from torch import Tensor

from kairots.limits import check
from kairots.metrics._point import _Series, weights


class WMAE(_Series):
    GROUP = "Point forecast > Scale-dependent"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "WMAE"
        weights: tuple[float, ...] = ()
        weights_over: Literal["channels", "horizon"] = "channels"

        def __post_init__(self) -> None:
            check(self)

    config: Config

    def terms(
        self, *, prediction: Tensor, target: Tensor, weight: Tensor, **context: Tensor
    ) -> tuple[Tensor, ...]:
        return (weight * (prediction - target).abs(), weight)

    def update(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> None:
        weight = weights(config=self.config, target=target)
        super().update(prediction=prediction, target=target, weight=weight, **context)

    def compute(self) -> float:
        _, *total = self.series()
        return float((total[0].sum() / total[1].sum()).item())
