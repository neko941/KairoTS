"""Compute normalized quantile CRPS of the channel sum within each trajectory.

TimeGrad uses GluonTS `MultivariateEvaluator` with `target_agg_funcs={"sum": np.sum}`.
It reports `m_sum_mean_wQuantileLoss` for quantiles from 0.05 through 0.95."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics.NormalizedCRPS import NormalizedCRPS


class CRPSSum(NormalizedCRPS):
    GROUP = "Probabilistic forecast > Distribution score"
    ROLES = ("metric",)
    TASKS = ("SampleForecasting",)
    NEEDS = ("samples", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(NormalizedCRPS.Config):
        name: str = "CRPSSum"

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        super().update(prediction=prediction.sum(dim=-2), target=target.sum(dim=-1))
