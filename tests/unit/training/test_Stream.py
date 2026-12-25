"""Stream: which windows arrive and which ones an update trains on."""

from typing import Any

import pytest

from kairots.runtime.contracts import ClientState
from kairots.training.Stream import Stream

WINDOWS: list[Any] = list(range(20))


def _select(*, stream: Stream, current_iteration: int) -> list[Any]:
    return stream.select(
        windows=WINDOWS,
        current_iteration=current_iteration,
        iterations=3,
        num_classes=None,
        state=ClientState(),
        seed=0,
    )


def test_rounds_bring_consecutive_windows_and_keep_the_newest() -> None:
    stream = Stream(config=Stream.Config(skip=2, first=4, step=3, history=5))
    arrivals = [
        stream.arriving(windows=WINDOWS, current_iteration=index) for index in range(3)
    ]
    assert arrivals == [[2, 3, 4, 5], [6, 7, 8], [9, 10, 11]]
    kept = [_select(stream=stream, current_iteration=index) for index in range(3)]
    assert kept == [[2, 3, 4, 5], [4, 5, 6, 7, 8], [7, 8, 9, 10, 11]]
    everything = Stream(config=Stream.Config(skip=2, first=4, step=3, history=0))
    assert _select(stream=everything, current_iteration=2) == list(range(2, 12))


def test_a_stream_that_runs_dry_is_refused() -> None:
    stream = Stream(config=Stream.Config(first=10, step=10))
    with pytest.raises(ValueError, match="needs 30"):
        stream.arriving(windows=WINDOWS, current_iteration=2)
