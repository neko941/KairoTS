"""Mergeable false alarm rate (FAR) for seizure detection.

Title: EEG-FuseFormer: A Transformer-Driven Feature Fusion Framework for Seizure Onset Prediction
Authors: Hariharan et al.
Venue: preprint
DOI: none
Preprint: arXiv:2606.02166v2
Code: none
ID: 2143775
Family: Classification > Predicted class
Tasks: Classification

FAR is the number of inter-ictal (negative) samples misclassified as seizures per hour of inter-ictal activity:
`FP / (negatives * stride_seconds / 3600)`.
`stride_seconds` is the clock time each scored sample represents, so overlapping windows do not multiply the recording time.
It is undefined (NaN) when there are no negative labels."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class FalseAlarmRate:
    GROUP = "Classification > Predicted class"
    ROLES = ("metric",)
    TASKS = ("Classification",)
    NEEDS = ("scores", "labels")
    DIRECTION = "min"

    # False positives, negatives.
    counts: Tensor | None = None

    @dataclass(kw_only=True)
    class Config:
        name: str = "FalseAlarmRate"
        # Clock seconds each scored sample stands for (the test-window hop).
        stride_seconds: float = 5.0

    def __init__(self, *, config: Config | None = None) -> None:
        self.config = config or self.Config()
        self.counts = None

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        if prediction.shape[-1] != 2:
            raise ValueError("FalseAlarmRate needs two class scores")
        if self.config.stride_seconds <= 0:
            raise ValueError("FalseAlarmRate needs stride_seconds > 0")
        positive = prediction.argmax(dim=-1).bool()
        target = target.bool()
        value = torch.stack([(positive & ~target).sum(), (~target).sum()])
        self.counts = value if self.counts is None else self.counts + value

    def merge(self, *, other: "FalseAlarmRate") -> None:
        if other.counts is not None:
            self.counts = (
                other.counts if self.counts is None else self.counts + other.counts
            )

    def compute(self) -> float:
        if self.counts is None:
            raise ValueError("FalseAlarmRate has no observations")
        false_positive, negative = self.counts.double()
        if negative == 0:
            return float("nan")
        hours = negative * self.config.stride_seconds / 3600
        return float((false_positive / hours).item())
