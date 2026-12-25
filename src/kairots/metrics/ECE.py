"""Expected calibration error: the gap between confidence and accuracy, averaged over equal-width confidence bins.

Guo et al., "On Calibration of Modern Neural Networks", ICML 2017, Eq. 3 (15 bins in the paper's experiments).
The confidence is the softmax probability of the predicted class.
Bin m holds confidences in `((m - 1) / bins, m / bins]`.
Each bin's sums merge exactly across batches and clients."""

from dataclasses import dataclass
from typing import Annotated

import torch
from torch import Tensor

from kairots.limits import Range, check


class ECE:
    GROUP = "Classification > Calibration"
    ROLES = ("metric",)
    TASKS = ("Classification",)
    NEEDS = ("scores", "labels")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config:
        name: str = "ECE"
        bins: Annotated[int, Range(low=1)] = 15

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config | None = None) -> None:
        self.config = config or self.Config()
        # Per bin: hits minus summed confidence, then the window count.
        self.sums: Tensor | None = None

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        confidence, predicted = prediction.double().softmax(dim=-1).max(dim=-1)
        bins = self.config.bins
        index = ((confidence * bins).ceil().long() - 1).clamp(0, bins - 1).flatten()
        gaps = (predicted == target).double() - confidence
        rows = torch.stack((gaps.flatten(), torch.ones_like(gaps).flatten()))
        sums = rows.new_zeros(2, bins).index_add_(1, index, rows)
        self.sums = sums if self.sums is None else self.sums + sums

    def merge(self, *, other: "ECE") -> None:
        if other.sums is not None:
            self.sums = other.sums if self.sums is None else self.sums + other.sums

    def compute(self) -> float:
        if self.sums is None:
            raise ValueError("ECE has no observations")
        gaps, counts = self.sums
        return float(gaps.abs().sum() / counts.sum())
