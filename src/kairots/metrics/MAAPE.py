"""Mean arctangent absolute percentage error.

Error type: Percentage
Caveat: Bounded, so very large errors count the same.
Error source: https://arxiv.org/abs/2203.10716 Eq. 23

It is the mean of `arctan(|prediction - target| / |target|)`, in radians.
A zero target scores pi / 2 unless the forecast is zero too, which leaves it undefined.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Mean


class MAAPE(_Mean):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "MAAPE"

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        return ((prediction - target) / target).abs().arctan()
