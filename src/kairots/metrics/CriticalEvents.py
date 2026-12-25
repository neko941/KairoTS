"""Percentage of critical events, how often an error exceeds a margin.

Error type: Counting
Caveat: Depends on the margin, which has the scale of the series when the error is absolute.
Error source: https://arxiv.org/abs/2203.10716 Eq. 52

It is the percentage of scored positions whose error exceeds `margin`.
`error` is `absolute`, or `percentage` for `100 * |prediction - target| / |target|`.
The paper leaves both to the user, so set `margin`: at 0 every inexact forecast counts.
A non-finite target marks an unscored position."""

from dataclasses import dataclass
from typing import Annotated, Literal

from torch import Tensor

from kairots.limits import Range, check
from kairots.metrics._point import _Mean


class CriticalEvents(_Mean):
    GROUP = "Point forecast > Counting"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "CriticalEvents"
        margin: Annotated[float, Range(low=0)] = 0.0
        error: Literal["absolute", "percentage"] = "absolute"

        def __post_init__(self) -> None:
            check(self)

    config: Config

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        error = (prediction - target).abs()
        if self.config.error == "percentage":
            error = 100 * error / target.abs()
        return 100.0 * (error > self.config.margin)
