"""Frozen reconstruction scoring with a calibrated anomaly threshold (TSLib).

Per client, each step's anomaly score is the channel-mean squared reconstruction error of the frozen global model.
A model with `anomaly_scores` (MDRS) scores the steps itself, reading each phase as one uninterrupted series.
Its mean score then takes the place of the reconstruction loss.
The threshold is the `100 - anomaly_ratio` percentile of calibration scores.
Test steps above it are predicted anomalous and scored against the labels.

- `calibration="validation"` (default) uses validation scores only.
- `calibration="train"` uses train scores only, for runs without validation.
- `calibration="train_test"` (TSLib) uses train scores and unlabeled test scores.
  The threshold then depends on test data.

Test labels never set the threshold.
Each client calibrates on its own scores, with its own parameters when the strategy keeps per-client models.
Train and validation phases report reconstruction loss only.
Test windows tile the test fold (`Predefined.series`), so the flattened scores form its timeline."""

from dataclasses import dataclass, field
from typing import Annotated, Any

import torch
from torch import Tensor

from kairots.evaluation._anomaly import AnomalyScoring
from kairots.limits import Range, check


@dataclass(kw_only=True)
class Calibrated(AnomalyScoring):
    GROUP = "Anomaly thresholds"
    GIVES = ("anomaly_predictions",)

    @dataclass(kw_only=True)
    class Config(AnomalyScoring.Config):
        # Phases whose scores set the threshold, per calibration.
        PHASES = {
            "train": ("train",),
            "validation": ("validation",),
            "train_test": ("train", "test"),
        }

        name: str = "Calibrated"
        metrics: dict[str, tuple[str, ...]] = field(
            default_factory=lambda: {"validation": (), "test": ("F1", "AdjustedF1")}
        )
        # Percent of calibration steps above the threshold (TSLib SMD: 0.5).
        anomaly_ratio: Annotated[
            float, Range(low=0.0, low_open=True, high=100.0, high_open=True)
        ] = 0.5
        calibration: str = "validation"

        def __post_init__(self) -> None:
            if self.calibration not in self.PHASES:
                raise ValueError(f"calibration must be one of {sorted(self.PHASES)}")
            check(self)

    config: Config

    def __init__(self, *, config: Config, loss_function: Any) -> None:
        super().__init__(config=config, loss_function=loss_function)

    def _predictions(
        self,
        *,
        phase: str,
        scores: Tensor,
        labels: Tensor,
        splits: dict[str, list[tuple[int, int]]],
        score: Any,
    ) -> tuple[Tensor, Tensor]:
        """Steps above the threshold set on the calibration phases' scores."""
        phases = self.config.PHASES[self.config.calibration]
        if not all(splits[name] for name in phases):
            raise ValueError(
                f"calibration={self.config.calibration!r} needs {phases} windows; "
                "set data.split.validation_ratio or calibration='train'"
            )
        calibration = torch.cat(
            [
                scores if name == phase else score(windows=splits[name])[0]
                for name in phases
            ]
        )
        threshold = torch.quantile(
            calibration.double(), 1 - self.config.anomaly_ratio / 100
        )
        return scores.double() > threshold, labels
