"""Latent prediction error and latent cosine alignment (Eq. 5), plus an optional decoded perceptual term.

The total (Eq. 5, Section 3.6) is `prediction_weight` alpha times a prediction term plus `alignment_weight` beta times an alignment term.
The prediction term is the mean over samples of the squared Frobenius distance between latent target and prediction.
The alignment term is one minus their window-level cosine.
The official code instead averages the squared error over steps and latent channels, and averages a cosine taken at each step; Eq. 5 is followed here.
A tuple prediction is the pair (latent prediction, decoded forecast) and a tuple target the pair (latent target, observation target).
The decoded forecast enters only when `perceptual_weight` is positive, as the Section 5.3.1 perceptual loss.
Plain tensors score the decoded forecast against observations in observation space, where MSE is the evaluation and checkpoint-selection score.
Non-finite targets are unscored positions (see `metrics/MSE.py`)."""

from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.metrics._mean import add, mean, merge


@dataclass(kw_only=True)
class PredictionAlignment:
    GROUP = "Point forecast > Latent"
    ROLES = ("loss",)
    TASKS = ("Forecasting",)
    NEEDS = ("latent_prediction", "target")
    DIRECTION = "min"

    total: Tensor | None = None
    count: Tensor | int | None = None

    @dataclass(kw_only=True)
    class Config:
        name: str = "PredictionAlignment"
        prediction_weight: float = 10.0
        alignment_weight: float = 15.0
        perceptual_weight: float = 0.0

    def __init__(self, *, config: Config | None = None) -> None:
        self.config = config or self.Config()
        self.total = None
        self.count = None

    def _latent_loss(self, *, prediction: Tensor, target: Tensor) -> Tensor:
        flat_target, flat_prediction = target.flatten(1), prediction.flatten(1)
        squared = (flat_target - flat_prediction).square().sum(dim=1)
        cosine = (flat_target * flat_prediction).sum(dim=1) / (
            flat_target.norm(dim=1) * flat_prediction.norm(dim=1)
        ).clamp_min(torch.finfo(prediction.dtype).eps)
        return (
            self.config.prediction_weight * squared
            + self.config.alignment_weight * (1 - cosine)
        ).mean()

    def __call__(
        self,
        *,
        prediction: Tensor | tuple[Tensor, Tensor],
        target: Tensor | tuple[Tensor, Tensor],
    ) -> Tensor:
        if isinstance(prediction, tuple):
            if not isinstance(target, tuple):
                raise ValueError("a latent tuple prediction needs a tuple target")
            latents, decoded = prediction
            latent_target, observation_target = target
            value = self._latent_loss(prediction=latents, target=latent_target)
            if self.config.perceptual_weight:
                scored = observation_target.isfinite()
                squared = torch.where(
                    scored, decoded - observation_target, 0.0
                ).square()
                value = value + self.config.perceptual_weight * (
                    squared.sum() / scored.sum().clamp_min(1)
                )
            return value
        if not isinstance(target, Tensor):
            raise ValueError("a tensor prediction needs a tensor target")
        scored = target.isfinite()
        squared = torch.where(scored, prediction - target, 0.0).square()
        count = scored.sum()
        if not count:
            raise ValueError("PredictionAlignment has no scored targets")
        return squared.sum() / count

    def update(
        self,
        *,
        prediction: Tensor | tuple[Tensor, Tensor],
        target: Tensor | tuple[Tensor, Tensor],
    ) -> None:
        first = prediction[0] if isinstance(prediction, tuple) else prediction
        count = first.shape[0]
        add(
            metric=self,
            total=self(prediction=prediction, target=target) * count,
            count=count,
        )

    def merge(self, *, other: PredictionAlignment) -> None:
        merge(metric=self, other=other)

    def compute(self) -> float:
        return mean(metric=self)
