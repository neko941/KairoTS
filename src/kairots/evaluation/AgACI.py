"""Aggregate adaptive prediction intervals online.

Title: Adaptive Conformal Predictions for Time Series
Authors: Zaffran et al.
Venue: International Conference on Machine Learning, 2022
DOI: none
Preprint: arXiv:2202.07282v2
Code: https://github.com/mzaffran/AdaptiveConformalPredictionsTimeSeries/tree/131656fe4c25251bad745f52db3c2d7cb1c24bbb
ID: 4959
Family: Evaluation
Tasks: Prediction intervals

The evaluator follows Algorithm 1 with separate lower/upper BOA mixtures and the gradient trick.
It requires one scalar response immediately after each prediction.
See https://proceedings.mlr.press/v162/zaffran22a.html.
"""

import math
from dataclasses import dataclass, field
from typing import Annotated, Any

import torch
from torch import Tensor, nn

from kairots.evaluation._conformal import _Conformal
from kairots.evaluation.ACI import ACI
from kairots.limits import Range, check

AUTHOR_GAMMA_GRID = (
    0.0,
    0.000005,
    0.00005,
    0.0001,
    0.0002,
    0.0003,
    0.0004,
    0.0005,
    0.0006,
    0.0007,
    0.0008,
    0.0009,
    0.001,
    0.002,
    0.003,
    0.004,
    0.005,
    0.006,
    0.007,
    0.008,
    0.009,
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
    0.06,
    0.07,
    0.08,
    0.09,
)


@dataclass(kw_only=True)
class AgACI(_Conformal):
    GROUP = "Prediction intervals"
    TASKS = ("Forecasting", "ProbabilisticForecasting")

    @dataclass(kw_only=True)
    class Config(_Conformal.Config):
        name: str = "AgACI"
        metrics: dict[str, tuple[str, ...]] = field(
            default_factory=lambda: {"validation": (), "test": ()}
        )
        # This is the author's simulation grid, not a paper-wide default.
        gamma_grid: tuple[float, ...] = AUTHOR_GAMMA_GRID
        # The author's synthetic simulation caps; the paper leaves M endpoint-specific.
        lower_cap: Annotated[float, Range(finite=True)] = -1000.0
        upper_cap: Annotated[float, Range(finite=True)] = 1000.0

        def __post_init__(self) -> None:
            super().__post_init__()
            if not self.gamma_grid or any(
                not math.isfinite(value) or value < 0 for value in self.gamma_grid
            ):
                raise ValueError(
                    "AgACI gamma_grid must contain finite nonnegative values"
                )
            check(self)
            if self.lower_cap > self.upper_cap:
                raise ValueError("AgACI lower_cap must not exceed upper_cap")
            if self.finetune_epochs:
                raise ValueError("AgACI requires a frozen forecaster")
            if self.inverse:
                raise ValueError("AgACI intervals are reported in scaled units")

    def __init__(self, *, config: Config, loss_function: Any) -> None:
        super().__init__(config=config, loss_function=loss_function)
        self.config: AgACI.Config = config
        self.aci = ACI(
            config=ACI.Config(miscoverage=config.miscoverage, score=config.score),
            loss_function=loss_function,
        )
        self.mode: str | None = None
        self.alpha_values = [config.miscoverage] * len(config.gamma_grid)
        self.lower_boa = _BOA(experts=len(config.gamma_grid))
        self.upper_boa = _BOA(experts=len(config.gamma_grid))
        self.pending_prediction: Tensor | None = None
        self.pending_score = 0.0
        self.pending_bounds: list[tuple[float, float]] = []
        self.pending_lower: list[float] = []
        self.pending_upper: list[float] = []
        self.pending_aggregate = (0.0, 0.0)
        self.errors: list[int] = []
        self.widths: list[float] = []

    def evaluation_batch_size(self, *, experiment: Any) -> int:
        return 1

    def expert_bounds(
        self, *, prediction: Tensor
    ) -> tuple[list[tuple[float, float]], list[float], list[float]]:
        bounds = []
        lower = []
        upper = []
        for alpha in self.alpha_values:
            self.aci.alpha_t = alpha
            interval = self.aci.prediction_interval(prediction=prediction)
            bounds.append(interval)
            lower.append(
                interval[0] if math.isfinite(interval[0]) else self.config.lower_cap
            )
            upper.append(
                interval[1] if math.isfinite(interval[1]) else self.config.upper_cap
            )
        return bounds, lower, upper

    def predict(
        self,
        *,
        phase: str,
        model: nn.Module,
        batch_x: Tensor,
        windows: list[tuple[int, int]],
    ) -> Tensor:
        prediction = super().predict(
            phase=phase, model=model, batch_x=batch_x, windows=windows
        )
        if self.mode is None:
            return prediction
        if prediction.numel() != self.aci.expected_prediction_values:
            raise ValueError("AgACI requires one scalar response per forecast step")
        self.pending_prediction = prediction.detach()
        if self.mode == "test":
            self.pending_bounds, self.pending_lower, self.pending_upper = (
                self.expert_bounds(prediction=prediction)
            )
            lower = self.lower_boa.predict(experts=self.pending_lower)
            upper = self.upper_boa.predict(experts=self.pending_upper)
            self.pending_aggregate = (lower, upper)
        return prediction

    def observe(
        self,
        *,
        phase: str,
        batch_x: Tensor,
        batch_y: Tensor,
        windows: list[tuple[int, int]],
    ) -> None:
        if self.mode is None:
            return
        if self.pending_prediction is None:
            raise RuntimeError("AgACI observed a target without a preceding prediction")
        self.pending_score = self.aci.conformity_score(
            prediction=self.pending_prediction, target=batch_y
        )
        if self.mode == "calibration":
            self.aci.scores.append(self.pending_score)
            return

        target = float(batch_y.reshape(-1)[0].item())
        lower, upper = self.pending_aggregate
        self.errors.append(int(lower > upper or target < lower or target > upper))
        self.widths.append(0.0 if lower > upper else upper - lower)
        self.lower_boa.update(
            experts=self.pending_lower,
            aggregate=lower,
            target=target,
            beta=self.config.miscoverage / 2,
        )
        self.upper_boa.update(
            experts=self.pending_upper,
            aggregate=upper,
            target=target,
            beta=1 - self.config.miscoverage / 2,
        )
        for index, ((expert_lower, expert_upper), gamma) in enumerate(
            zip(self.pending_bounds, self.config.gamma_grid, strict=True)
        ):
            error = int(
                expert_lower > expert_upper
                or target < expert_lower
                or target > expert_upper
            )
            self.alpha_values[index] += gamma * (self.config.miscoverage - error)
        self.aci.scores.append(self.pending_score)

    def evaluate(
        self,
        *,
        phase: str,
        model: nn.Module,
        clients: list[tuple[Tensor, dict[str, list[tuple[int, int]]]]],
        parameters: list[dict[str, Tensor]] | None = None,
        scales: list[tuple[Tensor, Tensor]] | None = None,
        models: list[nn.Module] | None = None,
        experiments: list[Any] | None = None,
        experiment: Any,
        view: Any,
        task: Any,
        device: torch.device,
    ) -> tuple[dict[str, float], list[dict[str, float]]]:
        def validate_scope() -> None:
            if models is not None or experiments is not None or len(clients) != 1:
                raise ValueError("AgACI supports exactly one client and one model")
            self.aci._validate_scope(experiment=experiment, task=task, clients=clients)

        return self.evaluate_calibrated_stream(
            phase=phase,
            model=model,
            clients=clients,
            parameters=parameters,
            scales=scales,
            models=models,
            experiments=experiments,
            experiment=experiment,
            view=view,
            task=task,
            device=device,
            validate_scope=validate_scope,
            reset_stream=self._reset_stream,
            has_calibration=lambda: bool(self.aci.scores),
            summarize=self._summarize_stream,
        )

    def _reset_stream(self) -> None:
        self.aci.scores = []
        self.alpha_values = [self.config.miscoverage] * len(self.config.gamma_grid)
        self.lower_boa = _BOA(experts=len(self.config.gamma_grid))
        self.upper_boa = _BOA(experts=len(self.config.gamma_grid))
        self.errors = []
        self.widths = []

    def _summarize_stream(
        self, *, metrics: dict[str, float], rows: list[dict[str, float]]
    ) -> tuple[dict[str, float], list[dict[str, float]]]:
        coverage = 1 - sum(self.errors) / len(self.errors)
        values = {
            "agaci_coverage": coverage,
            "agaci_miscoverage": 1 - coverage,
            "agaci_interval_width": sum(self.widths) / len(self.widths),
            "agaci_gamma_count": float(len(self.config.gamma_grid)),
            "agaci_steps": float(len(self.errors)),
        }
        metrics.update({f"pooled_{name}": value for name, value in values.items()})
        metrics.update({f"mean_client_{name}": value for name, value in values.items()})
        rows[0].update(values)
        return metrics, rows


class _BOA:
    """OPERA 1.2.0 BOA with its pinball gradient trick and uniform prior."""

    def __init__(self, *, experts: int) -> None:
        self.count = experts
        self.eta = [1.0] * experts
        self.variance = [0.0] * experts
        self.bound = [2.0**-20] * experts
        self.regret_sum = [0.0] * experts

    def weights(self) -> list[float]:
        if self.count == 1:
            return [1.0]
        logits = [
            math.log(rate) + rate * regret
            for rate, regret in zip(self.eta, self.regret_sum, strict=True)
        ]
        maximum = max(logits)
        values = [math.exp(value - maximum) for value in logits]
        total = sum(values)
        return [value / total for value in values]

    def predict(self, *, experts: list[float]) -> float:
        return sum(
            weight * expert
            for weight, expert in zip(self.weights(), experts, strict=True)
        )

    def update(
        self, *, experts: list[float], aggregate: float, target: float, beta: float
    ) -> None:
        if self.count == 1:
            return
        gradient = float(target < aggregate) - beta
        regrets = [(aggregate - expert) * gradient for expert in experts]
        for index, regret in enumerate(regrets):
            self.bound[index] = max(self.bound[index], abs(regret))
            bound2 = 2.0 ** math.ceil(math.log2(self.bound[index]))
            self.variance[index] += regret * regret
            variance_rate = (
                math.sqrt(math.log(self.count) / self.variance[index])
                if self.variance[index]
                else math.inf
            )
            self.eta[index] = min(1 / bound2, variance_rate)
            regularized = 0.5 * (
                regret
                - self.eta[index] * regret * regret
                + bound2 * (self.eta[index] * regret > 0.5)
            )
            self.regret_sum[index] += regularized
