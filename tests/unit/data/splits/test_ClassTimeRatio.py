from __future__ import annotations

import polars as pl
import pytest

from kairots.data.splits.ClassTimeRatio import ClassTimeRatio


def samples(*, labels: list[int], folds: list[str] | None = None) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "sample": list(range(len(labels))),
            "fold": folds or ["train"] * len(labels),
            "label": labels,
        }
    )


def test_each_class_is_cut_at_its_own_end() -> None:
    # Ten walking windows, then ten sitting: one cut across the recording would
    # leave only sitting in test.
    split = ClassTimeRatio().split(samples=samples(labels=[0] * 10 + [1] * 10))
    assert split["test"] == [8, 9, 18, 19]
    # The window before each cut is dropped.
    assert split["train"] == [*range(7), *range(10, 17)]
    assert split["validation"] == []


def test_split_is_deterministic_and_keeps_tiny_classes_in_train() -> None:
    frame = samples(labels=[0, 1, 1, 2, 2, 2, 2, 2])
    first = ClassTimeRatio().split(samples=frame)
    assert first == ClassTimeRatio().split(samples=frame)
    # One window: train. Two windows: one each, no gap (train keeps one).
    assert first["train"] == [0, 1, 3, 4, 5]
    assert first["test"] == [2, 7]


def test_interleaved_classes_keep_their_time_order() -> None:
    split = ClassTimeRatio(config=ClassTimeRatio.Config(gap=0)).split(
        samples=samples(labels=[0, 1] * 5)
    )
    assert split["test"] == [8, 9]
    assert len(split["train"]) == 8


def test_validation_sits_before_test() -> None:
    config = ClassTimeRatio.Config(test_ratio=0.2, validation_ratio=0.2)
    split = ClassTimeRatio(config=config).split(samples=samples(labels=[0] * 10))
    # One window is dropped at each cut (7 and 4).
    assert split == {"train": [0, 1, 2, 3], "validation": [5, 6], "test": [8, 9]}


def test_source_folds_are_kept_unless_ignored() -> None:
    frame = samples(labels=[0] * 5 + [0] * 5, folds=["train"] * 5 + ["test"] * 5)
    kept = ClassTimeRatio().split(samples=frame)
    assert kept["test"] == [4, 5, 6, 7, 8, 9]
    ignored = ClassTimeRatio(config=ClassTimeRatio.Config(ignore_folds=True)).split(
        samples=frame
    )
    assert ignored["test"] == [8, 9]


def test_config_rejects_bad_ratios_and_series_use() -> None:
    with pytest.raises(ValueError, match="test_ratio must be in"):
        ClassTimeRatio.Config(test_ratio=0.0)
    with pytest.raises(ValueError, match="no train"):
        ClassTimeRatio.Config(test_ratio=0.5, validation_ratio=0.5)
    with pytest.raises(ValueError, match="gap"):
        ClassTimeRatio.Config(gap=-1)
    with pytest.raises(ValueError, match="panel"):
        ClassTimeRatio().series()
