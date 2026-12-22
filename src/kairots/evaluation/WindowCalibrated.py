"""Calibrated scoring per window rather than per step (official FITS anomaly detection).

Each window's score is the mean squared reconstruction error over all its steps and channels.
Its label is 1 when any of its steps is anomalous.
The threshold, calibration phases and metrics are those of `Calibrated`, applied to the window sequence.
`AdjustedF1` then point-adjusts runs of consecutive anomalous windows, as the official code does.

The official FITS code thresholds on train plus its `val` loader scores:
the last 20% of train for SMD (`calibration="train"`), the test set for MSL, SMAP, PSM and SWaT (`calibration="train_test"`).
Its test windows step by 1 (SMD: 100); set `data.split.test_stride` to match."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from kairots.evaluation.Calibrated import Calibrated


@dataclass(kw_only=True)
class WindowCalibrated(Calibrated):
    GROUP = "Anomaly thresholds"

    @dataclass(kw_only=True)
    class Config(Calibrated.Config):
        name: str = "WindowCalibrated"

    def __init__(self, *, config: Config, loss_function: Any) -> None:
        super().__init__(config=config, loss_function=loss_function)

    def _scores(
        self,
        *,
        model: nn.Module,
        values: Tensor,
        windows: list[tuple[int, int]],
        experiment: Any,
        view: Any,
        task: Any,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Per-window scores and labels in window order, plus loss sum and count."""
        scores, labels, loss_sum, count = super()._scores(
            model=model,
            values=values,
            windows=windows,
            experiment=experiment,
            view=view,
            task=task,
            device=device,
        )
        if not windows:
            return scores, labels, loss_sum, count
        # Every window contributes the same number of steps, in window order.
        scores = scores.reshape(len(windows), -1).mean(dim=1)
        labels = labels.reshape(len(windows), -1).amax(dim=1)
        return scores, labels, loss_sum, count
