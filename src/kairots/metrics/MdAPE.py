"""Median absolute percentage error.

Error type: Percentage
Symmetry: Asymmetric; exchanging forecast and target changes it.
Caveat: Needs a meaningful zero; a zero target makes it infinite.
Error source: https://arxiv.org/abs/2203.10716 Eq. 17

It is the median of `100 * |prediction - target| / |target|`, in percent.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Median


class MdAPE(_Median):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Median.Config):
        name: str = "MdAPE"

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        return 100 * ((prediction - target) / target).abs()
