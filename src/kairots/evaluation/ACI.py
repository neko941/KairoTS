"""Adapt prediction interval coverage as observations arrive.

Title: Adaptive Conformal Inference Under Distribution Shift
Authors: Gibbs and Candès
Venue: Conference on Neural Information Processing Systems, 2021
DOI: none
Preprint: arXiv:2106.00170v3
Code: https://github.com/isgibbs/AdaptiveConformal/tree/b7fff0cbd2d3a1e954bc9c426327e355a402d2cd
ID: 1053093
Family: Evaluation
Tasks: Prediction intervals

ACI wraps one frozen point or quantile forecaster.
It uses held-out validation scores.
Then it reveals one scalar test target at a time before forming the next prediction set.
See https://arxiv.org/abs/2106.00170 and the original R reference at
https://github.com/isgibbs/AdaptiveConformal/tree/b7fff0cbd2d3a1e954bc9c426327e355a402d2cd.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn

from kairots.evaluation._conformal import _Conformal


@dataclass(kw_only=True)
class ACI(_Conformal):
    TASKS = ("Forecasting", "ProbabilisticForecasting")

    @dataclass(kw_only=True)
    class Config(_Conformal.Config):
        name: str = "ACI"
        metrics: dict[str, tuple[str, ...]] = field(
            default_factory=lambda: {"validation": (), "test": ()}
        )
        gamma: float = 0.005
        update_method: str = "simple"
        weighted_decay: float = 0.95
        # 0 uses the expanding history; a positive value caps the trailing scores.
        calibration_window: int = 0

        def __post_init__(self) -> None:
            super().__post_init__()
            if not math.isfinite(self.gamma) or self.gamma < 0:
                raise ValueError("ACI gamma must be nonnegative and finite")
            if self.update_method not in ("simple", "weighted"):
                raise ValueError("ACI update_method must be 'simple' or 'weighted'")
            if not 0 < self.weighted_decay < 1:
                raise ValueError("ACI weighted_decay must be in (0, 1)")
            if self.calibration_window < 0:
                raise ValueError("ACI calibration_window must be >= 0")
            if self.finetune_epochs:
                raise ValueError("ACI requires a frozen forecaster")
            if self.inverse:
                raise ValueError("ACI intervals are reported in scaled units")

    def __init__(self, *, config: Config, loss_function: Any) -> None:
        super().__init__(config=config, loss_function=loss_function)
        self.config: ACI.Config = config
        self.mode: str | None = None
        self.scores: list[float] = []
        self.errors: list[int] = []
        self.alpha_t = config.miscoverage
        self.pending_prediction: Tensor | None = None
        self.pending_threshold = 0.0
        self.pending_bounds = (0.0, 0.0)
        self.quantile_indices: tuple[int, int] | None = None
        self.expected_prediction_values = 1
        self.widths: list[float] = []
        self.weighted_error_sum = 0.0
        self.weight_sum = 0.0

    def evaluation_batch_size(self, *, experiment: Any) -> int:
        return 1

    @staticmethod
    def empirical_quantile(*, scores: list[float], probability: float) -> float:
        """The paper's inf-quantile: the ceil(p*n)-th order statistic."""
        if not scores:
            raise ValueError("ACI needs at least one calibration score")
        if probability <= 0:
            return -math.inf
        if probability > 1:
            return math.inf
        ordered = sorted(scores)
        rank = math.ceil(probability * len(ordered))
        return ordered[rank - 1]

    def threshold(self) -> float:
        """Current empirical score threshold, before the next target is revealed."""
        if self.alpha_t < 0:
            return math.inf
        if self.alpha_t > 1:
            return -math.inf
        return self.empirical_quantile(scores=self.scores, probability=1 - self.alpha_t)

    def prediction_interval(
        self, *, prediction: Tensor, threshold: float | None = None
    ) -> tuple[float, float]:
        """Return the current scalar set as closed lower and upper endpoints.

        ``lower > upper`` represents the empty set; infinite endpoints represent the full line.
        At alpha_t=0/1 the empirical quantile definition applies.
        """
        threshold = self.threshold() if threshold is None else threshold
        if self.alpha_t < 0:
            return -math.inf, math.inf
        if self.alpha_t > 1:
            return math.inf, -math.inf
        values = prediction.reshape(-1)
        if self.config.score == "absolute":
            center = float(values[0].item())
            return center - threshold, center + threshold
        if self.quantile_indices is None:
            raise RuntimeError("ACI CQR quantile indices were not initialized")
        lower_index, upper_index = self.quantile_indices
        return (
            float(values[lower_index].item()) - threshold,
            float(values[upper_index].item()) + threshold,
        )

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
        if self.mode is not None:
            if prediction.numel() != self.expected_prediction_values:
                raise ValueError("ACI requires one scalar response per forecast step")
            self.pending_prediction = prediction.detach()
            if self.mode == "test":
                self.pending_threshold = self.threshold()
                self.pending_bounds = self.prediction_interval(
                    prediction=prediction, threshold=self.pending_threshold
                )
        return prediction

    def conformity_score(self, *, prediction: Tensor, target: Tensor) -> float:
        """Compute the configured point-residual or CQR conformity score."""
        if target.numel() != 1 or not torch.isfinite(target).all():
            raise ValueError("ACI requires one finite scalar target per step")
        prediction = prediction.reshape(-1)
        target_value = float(target.reshape(-1)[0].item())
        if self.config.score == "absolute":
            score = abs(float(prediction[0].item()) - target_value)
        else:
            if self.quantile_indices is None:
                raise RuntimeError("ACI CQR quantile indices were not initialized")
            lower_index, upper_index = self.quantile_indices
            lower = float(prediction[lower_index].item())
            upper = float(prediction[upper_index].item())
            score = max(lower - target_value, target_value - upper)
        if not math.isfinite(score):
            raise ValueError("ACI conformity scores must be finite")
        return score

    def update_alpha(self, *, error: int) -> float:
        """Apply one observed miss indicator and return the un-clipped next alpha."""
        if error not in (0, 1):
            raise ValueError("ACI error must be 0 or 1")
        self.errors.append(error)
        if self.config.update_method == "simple":
            observed_error = float(error)
        else:
            self.weighted_error_sum = (
                self.config.weighted_decay * self.weighted_error_sum + error
            )
            self.weight_sum = self.config.weighted_decay * self.weight_sum + 1
            observed_error = self.weighted_error_sum / self.weight_sum
        self.alpha_t += self.config.gamma * (self.config.miscoverage - observed_error)
        return self.alpha_t

    def _append_score(self, *, score: float) -> None:
        self.scores.append(score)
        if (
            self.config.calibration_window
            and len(self.scores) > self.config.calibration_window
        ):
            del self.scores[: -self.config.calibration_window]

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
            raise RuntimeError("ACI observed a target without a preceding prediction")
        score = self.conformity_score(
            prediction=self.pending_prediction, target=batch_y
        )
        if self.mode == "calibration":
            self._append_score(score=score)
            return
        error = int(score > self.pending_threshold)
        lower, upper = self.pending_bounds
        self.widths.append(
            0.0
            if lower > upper
            else math.inf
            if math.isinf(lower) or math.isinf(upper)
            else upper - lower
        )
        self._append_score(score=score)
        self.update_alpha(error=error)

    def _validate_scope(
        self, *, experiment: Any, task: Any, clients: list[Any]
    ) -> None:
        if len(clients) != 1:
            raise ValueError("ACI supports exactly one sequential client")
        if experiment.lengths()[1] != 1:
            raise ValueError("ACI requires output_length=1 for immediate feedback")
        if experiment.lengths()[2] != 0:
            raise ValueError("ACI requires offset_length=0 for immediate feedback")
        if self.config.score == "absolute" and task.HEAD != "Forecasting":
            raise ValueError("ACI absolute score requires point Forecasting")
        if self.config.score == "cqr" and task.HEAD != "Quantile":
            raise ValueError("ACI CQR score requires ProbabilisticForecasting")
        self.quantile_indices = None
        if self.config.score == "cqr":
            quantile_count = experiment.task.num_quantiles
            self.expected_prediction_values = quantile_count
            levels = [
                (index + 1) / (quantile_count + 1) for index in range(quantile_count)
            ]
            requested = (self.config.miscoverage / 2, 1 - self.config.miscoverage / 2)
            indices = tuple(
                min(range(quantile_count), key=lambda index: abs(levels[index] - level))
                for level in requested
            )
            if any(
                not math.isclose(levels[index], level, rel_tol=0, abs_tol=1e-9)
                for index, level in zip(indices, requested, strict=True)
            ):
                raise ValueError(
                    "ACI CQR requires model quantile levels at miscoverage/2 and "
                    "1 - miscoverage/2"
                )
            self.quantile_indices = (indices[0], indices[1])
        else:
            self.expected_prediction_values = 1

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
            if models is not None or experiments is not None:
                raise ValueError("ACI does not support heterogeneous client models")
            self._validate_scope(experiment=experiment, task=task, clients=clients)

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
            has_calibration=lambda: bool(self.scores),
            summarize=self._summarize_stream,
        )

    def _reset_stream(self) -> None:
        self.scores = []
        self.errors = []
        self.widths = []
        self.weighted_error_sum = 0.0
        self.weight_sum = 0.0
        self.alpha_t = self.config.miscoverage

    def _summarize_stream(
        self, *, metrics: dict[str, float], rows: list[dict[str, float]]
    ) -> tuple[dict[str, float], list[dict[str, float]]]:
        coverage = 1 - sum(self.errors) / len(self.errors)
        values = {
            "aci_coverage": coverage,
            "aci_miscoverage": 1 - coverage,
            "aci_interval_width": sum(self.widths) / len(self.widths),
            "aci_alpha_final": self.alpha_t,
            "aci_steps": float(len(self.errors)),
        }
        metrics.update({f"pooled_{name}": value for name, value in values.items()})
        metrics.update({f"mean_client_{name}": value for name, value in values.items()})
        rows[0].update(values)
        return metrics, rows
