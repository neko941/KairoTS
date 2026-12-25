"""Metrics over a whole scored timeline, where the order of the steps matters.

Each `update` is one complete series; several series are never joined into one timeline."""

from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
from torch import Tensor


def events(*, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and last step of every run of anomalous steps."""
    edges = np.diff(labels.astype(np.int8), prepend=0, append=0)
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1


class Timeline:
    """Score each series alone; the pooled value is the mean over series."""

    @dataclass(kw_only=True)
    class Config:
        name: str = "Timeline"

    def __init__(self, *, config: Config | None = None) -> None:
        self.config = config or self.Config()
        self.values: list[float] = []

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        """Add one series: its anomaly scores and 0/1 labels, in time order."""
        if prediction.ndim != 1 or prediction.shape != target.shape:
            raise ValueError(
                f"{type(self).__name__} needs one score per step of one series"
            )
        labels = target.detach().cpu().numpy() == 1
        # Without both classes no curve exists.
        self.values.append(
            float("nan")
            if labels.all() or not labels.any()
            else self.score(
                scores=prediction.detach().cpu().double().numpy(), labels=labels
            )
        )

    @abstractmethod
    def score(self, *, scores: np.ndarray, labels: np.ndarray) -> float:
        """The metric of one series."""

    def merge(self, *, other: "Timeline") -> None:
        self.values += other.values

    def compute(self) -> float:
        if not self.values:
            raise ValueError(f"{type(self).__name__} has no observations")
        defined = [value for value in self.values if value == value]
        return sum(defined) / len(defined) if defined else float("nan")
