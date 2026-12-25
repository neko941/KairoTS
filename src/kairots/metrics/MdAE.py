"""Median absolute error.

Error type: Scale-dependent
Caveat: Only meaningful when every series has the same scale.
Error source: https://arxiv.org/abs/2203.10716 Eq. 12

It is the median of `|prediction - target|` over every scored position.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Median


class MdAE(_Median):
    GROUP = "Point forecast > Scale-dependent"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Median.Config):
        name: str = "MdAE"

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        return (prediction - target).abs()
