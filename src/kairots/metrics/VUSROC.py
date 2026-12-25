"""Volume under the ROC surface over anomaly buffer widths.

Title: Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection
Authors: Paparrizos et al.
Venue: Proceedings of the VLDB Endowment, 2022
DOI: 10.14778/3551793.3551830
Preprint: none
Code: https://github.com/Key5n/IncFed-MDRS/tree/c9c85ee208df741afc91cc986a1f7fca541e2610
ID: none
Family: Anomaly detection > Threshold-free
Tasks: Anomaly detection

Every labeled anomaly gets a buffer whose label decays with the square root of the distance.
Each buffer width from 0 to `window` gives one range-based curve; the metric is the mean area over the widths.
Recall is multiplied by the share of anomalies with at least one detected step.
The curve uses `thresholds` scores evenly spaced by rank.
Scores are ranked once and each width costs one cumulative sum, with the same values as the per-threshold loops of the linked code.
"""

from dataclasses import dataclass
from typing import Annotated

import numpy as np

from kairots.limits import Range, check
from kairots.metrics._timeline import Timeline, events


class VUSROC(Timeline):
    GROUP = "Anomaly detection > Threshold-free"
    ROLES = ("metric",)
    TASKS = ("AnomalyDetection",)
    NEEDS = ("anomaly_scores", "labels")
    DIRECTION = "max"
    PHASES = ("test",)

    @dataclass(kw_only=True)
    class Config(Timeline.Config):
        name: str = "VUSROC"
        # Largest buffer, in steps; half of it lies on each side of an anomaly.
        window: Annotated[int, Range(low=0)] = 100
        # Points on each curve.
        thresholds: Annotated[int, Range(low=1)] = 250

        def __post_init__(self) -> None:
            check(self)

    config: Config

    def score(self, *, scores: np.ndarray, labels: np.ndarray) -> float:
        starts, ends = events(labels=labels)
        order = np.argsort(-scores, kind="stable")
        ranked = scores[order]
        cuts = ranked[
            np.linspace(0, len(scores) - 1, self.config.thresholds).astype(int)
        ]
        # Steps flagged at each threshold, ties included.
        flagged = np.searchsorted(-ranked, -cuts, side="right")
        hits = np.cumsum(labels[order])[flagged - 1]
        areas = [
            self.area(
                hits=hits,
                flagged=flagged,
                steps=len(scores),
                anomalous=int(labels.sum()),
                credit=np.cumsum(
                    buffer_labels(
                        labels=labels, starts=starts, ends=ends, window=window
                    )[order]
                )[flagged - 1],
                found=detected(
                    scores=scores, cuts=cuts, starts=starts, ends=ends, window=window
                ),
            )
            for window in range(self.config.window + 1)
        ]
        return float(np.mean(areas))

    @classmethod
    def area(
        cls,
        *,
        hits: np.ndarray,
        flagged: np.ndarray,
        steps: int,
        anomalous: int,
        credit: np.ndarray,
        found: np.ndarray,
    ) -> float:
        """Area for one buffer width, from the counts at each threshold.

        `credit` is the summed buffer label of the flagged steps and `found` the share of detected anomalies."""
        positives = anomalous + credit / 2
        recall = np.minimum((hits + credit) / positives, 1) * found
        return cls.integrate(
            recall=recall,
            false_alarms=(flagged - hits - credit) / (steps - positives),
            precision=(hits + credit) / flagged,
        )

    @staticmethod
    def integrate(
        *, recall: np.ndarray, false_alarms: np.ndarray, precision: np.ndarray
    ) -> float:
        return float(
            np.trapezoid(np.r_[0, recall, 1], np.r_[0, false_alarms, 1]),
        )


def buffer_labels(
    *, labels: np.ndarray, starts: np.ndarray, ends: np.ndarray, window: int
) -> np.ndarray:
    """Labels of the steps around the anomalies; 0 inside them and beyond the buffers."""
    extra = np.zeros(len(labels))
    for start, end in zip(starts, ends, strict=True):
        after = np.arange(end + 1, min(end + window // 2 + 1, len(labels)))
        extra[after] += np.sqrt(1 - (after - end) / max(window, 1))
        before = np.arange(max(start - window // 2, 0), start)
        extra[before] += np.sqrt(1 - (start - before) / max(window, 1))
    return np.where(labels, 0, np.minimum(extra, 1))


def detected(
    *,
    scores: np.ndarray,
    cuts: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    window: int,
) -> np.ndarray:
    """Share of buffered anomalies holding a flagged step, at each threshold.

    Anomalies whose buffers touch count as one."""
    half = window // 2
    split = np.flatnonzero(ends[:-1] + half >= starts[1:] - half) + 1
    first = np.delete(starts, split) - half
    last = np.delete(ends, split - 1) + half
    peaks = np.array(
        [
            scores[max(low, 0) : high + 1].max()
            for low, high in zip(first, last, strict=True)
        ]
    )
    return (peaks[None] >= cuts[:, None]).mean(axis=1)
