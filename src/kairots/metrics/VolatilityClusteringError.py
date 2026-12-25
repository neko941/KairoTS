"""Mergeable volatility-clustering check applies `ACFError` to absolute values.

It measures the mean absolute difference between real and generated autocorrelation of `|x|`.
It uses lags 1 to `LAGS` within windows.
This is a stylized fact of returns: large moves follow large moves."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics.ACFError import ACFError


class VolatilityClusteringError(ACFError):
    GROUP = "Generation > Dependence"
    ROLES = ("metric",)
    TASKS = ("Generation",)
    NEEDS = ("samples", "target")
    PHASES = ("test",)
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(ACFError.Config):
        name: str = "VolatilityClusteringError"

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        super().update(prediction=prediction.abs(), target=target.abs())
