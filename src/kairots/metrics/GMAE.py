"""Geometric mean absolute error.

Error type: Scale-dependent
Caveat: A single near-zero error can make a model look best, whatever its other errors are.
Error source: https://arxiv.org/abs/2203.10716 Eqs. 13-14

It is the exponential of the mean log absolute error.
The geometric root mean squared error (GRMSE) is the same number, as the paper states.
A non-finite target marks an unscored position."""

import math
from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Mean


class GMAE(_Mean):
    GROUP = "Point forecast > Scale-dependent"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "GMAE"

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        return (prediction - target).abs().log()

    def compute(self) -> float:
        return math.exp(super().compute())
