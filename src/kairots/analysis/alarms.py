"""Persistence-filtered alarm events and their event-level sensitivity, false-prediction rate and lead time.

Title: CG-MambaNet: A spatiotemporal framework for cross-patient epileptic seizure prediction using CNN-GCN-Mamba-BiLSTM with event-level clinical evaluation
Authors: Chen et al.
Venue: preprint
DOI: none
Preprint: arXiv:2606.08226v1
Code: none
ID: 2149457
Family: Analysis
Tasks: Classification

Window probabilities come once per second, `p[t]` for the window ending at second t of one recording.
`risk` is their 60 s causal mean (Eq 9); seconds before a full minute of history are not scored.
`threshold` is the Youden-optimal operating point of validation scores (Eq 10).
An alarm triggers once the risk stays at or above it for `on_seconds` (30), and resets after `off_seconds` (60) below it.
The event spans from its trigger to its last second at or above the threshold.
The lead time is measured from that trigger (user decision; the paper does not name the instant, Eq 12).
An event is a true positive when it overlaps any 30 min preictal period, otherwise a false prediction (Eq 11).
A seizure no event overlaps is missed.
Interictal time excludes the first minute and every span from 4 h before an onset to 4 h after its end.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(kw_only=True)
class Seizure:
    onset: float
    end: float


@dataclass(kw_only=True)
class Recording:
    """One recording's probabilities, one per second, and its seizures in seconds from its start."""

    probabilities: np.ndarray
    seizures: list[Seizure]


@dataclass(kw_only=True)
class Events:
    true_positives: int
    false_positives: int
    missed: int
    interictal_hours: float
    lead_minutes: list[float]

    @property
    def sensitivity(self) -> float:
        found = self.true_positives + self.missed
        return self.true_positives / found if found else float("nan")

    @property
    def false_prediction_rate(self) -> float:
        hours = self.interictal_hours
        return self.false_positives / hours if hours else float("nan")

    @property
    def mean_lead_minutes(self) -> float:
        return float(np.mean(self.lead_minutes)) if self.lead_minutes else float("nan")


def youden_threshold(*, scores: np.ndarray, labels: np.ndarray) -> float:
    """The score maximizing sensitivity + specificity - 1 (Eq 10), over the observed scores."""
    positives, negatives = labels.sum(), (1 - labels).sum()
    if not positives or not negatives:
        raise ValueError("youden_threshold needs both classes")
    order = np.argsort(-scores, kind="stable")
    ranked, hits = scores[order], labels[order]
    true_rate = np.cumsum(hits) / positives
    false_rate = np.cumsum(1 - hits) / negatives
    # Only the last of tied scores is a reachable cut.
    last = np.r_[ranked[1:] != ranked[:-1], True]
    best = np.argmax(np.where(last, true_rate - false_rate, -np.inf))
    return float(ranked[best])


def risk(*, probabilities: np.ndarray, history: int = 60) -> np.ndarray:
    """Causal `history`-second mean; NaN until a full history exists (Eq 9)."""
    cumulative = np.r_[0.0, np.cumsum(probabilities, dtype=float)]
    curve = np.full(len(probabilities), np.nan)
    curve[history - 1 :] = (cumulative[history:] - cumulative[:-history]) / history
    return curve


def alarms(
    *, curve: np.ndarray, threshold: float, on_seconds: int = 30, off_seconds: int = 60
) -> list[tuple[int, int]]:
    """(trigger, last second above) of each persistence-filtered alarm event."""
    events: list[tuple[int, int]] = []
    above = below = 0
    trigger = last = -1
    for second, value in enumerate(curve):
        high = not np.isnan(value) and value >= threshold
        above = above + 1 if high else 0
        below = 0 if high else below + 1
        if trigger < 0:
            if above >= on_seconds:
                trigger = last = second
        elif high:
            last = second
        elif below >= off_seconds:
            events.append((trigger, last))
            trigger = -1
    if trigger >= 0:
        events.append((trigger, last))
    return events


def evaluate(
    *,
    recordings: list[Recording],
    threshold: float,
    preictal_seconds: float = 1800,
    buffer_seconds: float = 4 * 3600,
    history: int = 60,
) -> Events:
    """Event-level metrics (Eqs 11-12) summed over a patient's recordings."""
    true_positives = false_positives = missed = 0
    interictal = 0.0
    lead: list[float] = []
    for recording in recordings:
        curve = risk(probabilities=recording.probabilities, history=history)
        seconds = np.arange(len(curve))
        excluded = seconds < history
        for seizure in recording.seizures:
            excluded |= (seconds >= seizure.onset - buffer_seconds) & (
                seconds <= seizure.end + buffer_seconds
            )
        interictal += (~excluded).sum() / 3600
        periods = [
            (seizure.onset - preictal_seconds, seizure.onset)
            for seizure in recording.seizures
        ]
        found = [False] * len(periods)
        for trigger, last in alarms(curve=curve, threshold=threshold):
            hit = [
                index
                for index, (start, onset) in enumerate(periods)
                if trigger < onset and last >= start
            ]
            if not hit:
                false_positives += 1
                continue
            true_positives += 1
            for index in hit:
                found[index] = True
            lead.append((periods[hit[0]][1] - trigger) / 60)
        missed += found.count(False)
    return Events(
        true_positives=true_positives,
        false_positives=false_positives,
        missed=missed,
        interictal_hours=interictal,
        lead_minutes=lead,
    )
