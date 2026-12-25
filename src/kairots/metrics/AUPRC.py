"""Average precision: the area under the precision-recall curve as a step sum.

Each distinct score is a threshold; precision there is weighted by the recall it adds.
No curve is interpolated, so the value matches scikit-learn's `average_precision_score`."""

from dataclasses import dataclass

import torch

from kairots.metrics.AUROC import AUROC


class AUPRC(AUROC):
    GROUP = "Classification > Threshold-free"
    ROLES = ("metric",)
    TASKS = ("Classification", "AnomalyDetection")
    NEEDS = ("scores", "labels")
    DIRECTION = "max"

    @dataclass(kw_only=True)
    class Config(AUROC.Config):
        name: str = "AUPRC"

    def compute(self) -> float:
        if not self.scores:
            raise ValueError("AUPRC has no observations")
        scores, labels = torch.cat(self.scores), torch.cat(self.labels) == 1
        positives = int(labels.sum())
        if positives == 0:
            return float("nan")
        scores, order = scores.sort(descending=True)
        # The last position of each run of equal scores is one threshold.
        last = torch.cat([scores[1:] != scores[:-1], scores.new_ones(1).bool()])
        hits = labels[order].cumsum(0)[last].double()
        flagged = torch.nonzero(last).flatten().double().to(hits.device) + 1
        gained = torch.diff(hits, prepend=hits.new_zeros(1))
        return float((gained * hits / flagged).sum() / positives)
