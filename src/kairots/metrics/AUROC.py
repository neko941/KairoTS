"""Binary area under the ROC curve over class or anomaly scores (ties share their mean rank).

Exact AUROC is not a sum of per-batch statistics.
The accumulator keeps every score and label.
It merges batches by concatenation."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class AUROC:
    GROUP = "Classification > Threshold-free"
    ROLES = ("metric",)
    TASKS = ("Classification", "AnomalyDetection")
    NEEDS = ("scores", "labels")
    DIRECTION = "max"

    scores: list[Tensor]
    labels: list[Tensor]

    @dataclass(kw_only=True)
    class Config:
        name: str = "AUROC"

    def __init__(self, *, config: Config | None = None) -> None:
        self.scores = []
        self.labels = []

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        # An anomaly score already ranks the steps, one number per label.
        if prediction.shape != target.shape:
            if prediction.shape[-1] != 2:
                raise ValueError(f"{type(self).__name__} needs two class scores")
            # Logit margin: monotone in the positive-class probability.
            prediction = prediction[..., 1] - prediction[..., 0]
        self.scores.append(prediction.detach().double())
        self.labels.append(target.detach())

    def merge(self, *, other: "AUROC") -> None:
        self.scores += other.scores
        self.labels += other.labels

    def compute(self) -> float:
        if not self.scores:
            raise ValueError("AUROC has no observations")
        scores, labels = torch.cat(self.scores), torch.cat(self.labels) == 1
        positives = int(labels.sum())
        negatives = labels.numel() - positives
        if positives == 0 or negatives == 0:
            return float("nan")
        _, inverse, counts = torch.unique(
            scores, return_inverse=True, return_counts=True
        )
        mean_rank = counts.cumsum(0).double() - (counts.double() - 1) / 2
        rank_sum = mean_rank[inverse][labels].sum()
        return float(
            ((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))
        )
