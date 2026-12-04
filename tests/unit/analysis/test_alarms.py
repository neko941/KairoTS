"""CG-MambaNet event-level evaluation (arXiv:2606.08226v1, Eqs 9-12)."""

import numpy as np
import pytest

from kairots.analysis.alarms import (
    Recording,
    Seizure,
    alarms,
    evaluate,
    risk,
    youden_threshold,
)


def test_risk_is_a_causal_minute_mean() -> None:
    curve = risk(probabilities=np.arange(100, dtype=float))
    assert np.isnan(curve[:59]).all()
    assert curve[59] == pytest.approx(np.arange(60).mean())
    assert curve[99] == pytest.approx(np.arange(40, 100).mean())


def test_alarm_needs_30_seconds_and_resets_after_60() -> None:
    curve = np.zeros(400)
    curve[10:39] = 1  # 29 s: no alarm.
    curve[100:140] = 1  # Triggers at 129.
    curve[170:180] = 1  # 30 s below then back: same event.
    curve[300:330] = 1  # After a 60 s reset: a new event at 329.
    assert alarms(curve=curve, threshold=0.5) == [(129, 179), (329, 329)]


def test_youden_picks_the_best_observed_cut() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.2])
    labels = np.array([1, 1, 0, 0, 1, 0])
    assert youden_threshold(scores=scores, labels=labels) == 0.8


def test_events_count_true_false_missed_and_lead_time() -> None:
    probabilities = np.zeros(6 * 3600)
    # Seizure at 3 h: an alarm 20 min before it overlaps its preictal half hour.
    onset = 3 * 3600
    probabilities[onset - 1260 : onset - 600] = 1
    # A false alarm in the first hour, a second seizure at 5.5 h never alarmed.
    probabilities[600:900] = 1
    recording = Recording(
        probabilities=probabilities,
        seizures=[
            Seizure(onset=onset, end=onset + 60),
            Seizure(onset=5.5 * 3600, end=5.5 * 3600 + 60),
        ],
    )
    events = evaluate(recordings=[recording], threshold=0.5)
    assert (events.true_positives, events.false_positives, events.missed) == (1, 1, 1)
    assert events.sensitivity == 0.5
    # The risk crosses 0.5 after 30 s of ones; the alarm after 30 more.
    assert events.lead_minutes == [pytest.approx((1260 - 58) / 60)]
    # Every second lies within 4 h of a seizure but the first 60 are not scored either.
    assert events.interictal_hours == 0
    assert np.isnan(events.false_prediction_rate)
