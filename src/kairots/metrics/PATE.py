"""Precision-recall area that weights detections by their distance to an anomaly.

Title: PATE: Proximity-Aware Time Series Anomaly Evaluation
Authors: Ghorbani et al.
Venue: ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 2024
DOI: 10.1145/3637528.3671971
Preprint: arXiv:2405.12096v1
Code: https://github.com/Raminghorbanii/PATE/tree/2d358ce1b065674fcdadda115a08bbe6376273d0
ID: 87203
Family: Anomaly detection > Threshold-free
Tasks: Anomaly detection

A flagged step inside an anomaly is a true positive.
One in the buffer before or after counts partly as true and partly as false positive, by its distance to the anomaly's steps.
An early alarm counts only if the anomaly itself is also detected.
In a partly detected anomaly a missed step weighs less the later it comes.
The area is averaged over every pair of early and late buffer sizes.
The thresholds are percentiles of the scores that shape the curve, as in version 0.1.1 of the authors' package.
"""

from dataclasses import dataclass
from typing import Annotated

import numpy as np

from kairots.limits import Range, check
from kairots.metrics._timeline import Timeline, events


class PATE(Timeline):
    GROUP = "Anomaly detection > Threshold-free"
    ROLES = ("metric",)
    TASKS = ("AnomalyDetection",)
    NEEDS = ("anomaly_scores", "labels")
    DIRECTION = "max"
    PHASES = ("test",)

    @dataclass(kw_only=True)
    class Config(Timeline.Config):
        name: str = "PATE"
        # Largest buffer before and after an anomaly, in steps.
        early_buffer: Annotated[int, Range(low=0)] = 100
        delayed_buffer: Annotated[int, Range(low=0)] = 100
        # Buffer sizes are 0 and this many even steps up to the largest.
        buffer_splits: Annotated[int, Range(low=1)] = 1
        # Points on each curve.
        thresholds: Annotated[int, Range(low=2)] = 250

        def __post_init__(self) -> None:
            check(self)

    config: Config

    def score(self, *, scores: np.ndarray, labels: np.ndarray) -> float:
        config = self.config
        starts, ends = events(labels=labels)
        early, delayed = (
            np.linspace(0, largest, config.buffer_splits + 1, dtype=int)
            for largest in (config.early_buffer, config.delayed_buffer)
        )
        zones = [
            proximity(
                starts=starts, ends=ends, steps=len(scores), early=before, delayed=after
            )
            for before in early
            for after in delayed
        ]
        cuts = np.percentile(
            corners(scores=scores, labels=labels),
            np.linspace(100, 0, config.thresholds),
        )
        # [zone pair, threshold]
        precision = np.empty((len(zones), len(cuts)))
        recall = np.empty_like(precision)
        for column, cut in enumerate(cuts):
            flagged = scores >= cut
            found, missed = coverage(flagged=flagged, starts=starts, ends=ends)
            for row, (before, after, owner) in enumerate(zones):
                credit = after + before * found[owner]
                true = credit[flagged].sum() + (flagged & labels).sum()
                # Every flagged step is split between true and false positive.
                precision[row, column] = true / max(flagged.sum(), 1)
                recall[row, column] = true / (true + missed) if true else 0.0
        return float(
            np.mean(
                [area(recall=r, precision=p) for r, p in zip(recall, precision)],
            )
        )


def corners(*, scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Distinct scores, descending, without those inside a straight run of the curve."""
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    last = np.r_[np.flatnonzero(np.diff(ranked)), len(ranked) - 1]
    hits = np.cumsum(labels[order])[last]
    if len(hits) > 2:
        change = np.diff(hits) != 0
        last = last[np.r_[True, change[:-1] | change[1:], True]]
    return ranked[last]


def proximity(
    *, starts: np.ndarray, ends: np.ndarray, steps: int, early: int, delayed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """True-positive weight of each step before and after an anomaly, and the anomaly it precedes.

    A step's weight falls linearly with its mean distance to the anomaly, down to 0 at the buffer's edge.
    A buffer stops at the next anomaly, and an early buffer starts after the previous late one."""
    before, after = np.zeros(steps), np.zeros(steps)
    owner = np.zeros(steps, dtype=int)
    free = 0
    for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
        centre = (start + end) / 2
        limit = starts[index + 1] if index + 1 < len(starts) else steps
        first = max(start - early, free)
        zone = np.arange(first, start)
        before[zone] = 1 - (centre - zone) / (centre - first)
        owner[zone] = index
        last = min(end + delayed, limit - 1)
        zone = np.arange(end + 1, last + 1)
        after[zone] = 1 - (zone - centre) / (last - centre) if len(zone) else 0
        free = last + 1
    return before, after, owner


def coverage(
    *, flagged: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> tuple[np.ndarray, float]:
    """Whether each anomaly has a flagged step, and the total weight of the missed steps.

    A missed step weighs 1 up to the length of the first detected run after the onset, then less with distance."""
    found = np.zeros(len(starts), dtype=bool)
    missed = 0.0
    for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
        hits = flagged[start : end + 1]
        if hits.all():
            found[index] = True
            continue
        if not hits.any():
            missed += len(hits)
            continue
        found[index] = True
        onset = int(hits.argmax())
        rest = hits[onset:]
        run = len(rest) if rest.all() else int(rest.argmin())
        late = np.flatnonzero(~hits)
        spread = len(hits) * (len(hits) - 1) / 2
        distance = (run + 1) * late - run * (run + 1) / 2
        missed += float(np.where(late <= run, 1.0, 1 - distance / spread).sum())
    return found, missed


def area(*, recall: np.ndarray, precision: np.ndarray) -> float:
    """Trapezoid area from (0, 1) over the points where recall does not fall."""
    recall, precision = np.r_[0, recall], np.r_[1, precision]
    # Equal recalls differ in their last bits by summation order; both points stay.
    kept = recall >= np.maximum.accumulate(recall) - 1e-12
    return float(np.trapezoid(precision[kept], recall[kept]))
