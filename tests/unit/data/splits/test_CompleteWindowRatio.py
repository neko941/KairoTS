from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from kairots.data.splits.CompleteWindowRatio import CompleteWindowRatio


def _frame(*, count: int, gap: int | None = None) -> pl.DataFrame:
    dates = [
        index for index in range(count + (1 if gap is not None else 0)) if index != gap
    ]
    return pl.DataFrame({"date": dates, "v": np.arange(len(dates), dtype=np.float32)})


@pytest.mark.parametrize("gap", [None, 15])
def test_complete_window_ratio_target_ranges_are_disjoint_and_cover(
    *, gap: int | None
) -> None:
    frame = _frame(count=80, gap=gap).with_columns(pl.col("date").cast(pl.Int64))
    splits = CompleteWindowRatio().split(
        frame=frame,
        input_length=5,
        output_length=3,
        offset_length=0,
        ratios=(0.6, 0.2, 0.2),
        channels=("v",),
        lookback_crosses_boundary=True,
        min_windows=2,
    )
    target_sets = [
        {
            int(frame["date"][position])
            for _, target in splits[name]
            for position in range(target, target + 3)
        }
        for name in ("train", "validation", "test")
    ]
    assert all(
        not target_sets[left] & target_sets[right]
        for left, right in ((0, 1), (0, 2), (1, 2))
    )


def test_complete_window_ratio_cuts_rows_independent_of_window_lengths() -> None:
    frame = _frame(count=200).with_columns(pl.col("date").cast(pl.Int64))
    for input_length, output_length in ((5, 3), (20, 10)):
        splits = CompleteWindowRatio().split(
            frame=frame,
            input_length=input_length,
            output_length=output_length,
            offset_length=0,
            ratios=(0.8, 0.0, 0.2),
            channels=("v",),
            lookback_crosses_boundary=False,
            min_windows=1,
        )
        # Row 160 is the border for every window length.
        assert max(target for _, target in splits["train"]) + output_length == 160
        assert min(start for start, _ in splits["test"]) == 160


def test_complete_window_ratio_skips_gaps_and_nans_without_a_three_split_floor() -> (
    None
):
    frame = _frame(count=26).with_columns(pl.col("date").cast(pl.Int64))
    frame = frame.with_columns(
        pl.when(pl.col("date") == 3).then(None).otherwise(pl.col("v")).alias("v")
    )
    splits = CompleteWindowRatio().split(
        frame=frame,
        input_length=1,
        output_length=1,
        offset_length=0,
        ratios=(0.5, 0.0, 0.5),
        channels=("v",),
        lookback_crosses_boundary=True,
        min_windows=10,
    )
    # 25 windows of two rows, minus the two that touch the missing row 3.
    assert len(splits["train"]) + len(splits["test"]) == 23
    assert not splits["validation"]
    assert all(start not in (2, 3) for start, _ in splits["train"] + splits["test"])
    gapped = _frame(count=20, gap=10).with_columns(pl.col("date").cast(pl.Int64))
    assert CompleteWindowRatio._starts(
        frame=gapped, channels=("v",), length=3
    ).tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17]


def test_complete_window_ratio_counts_month_starts_in_months() -> None:
    from datetime import datetime

    months = [datetime(1998 + index // 12, index % 12 + 1, 1) for index in range(24)]
    frame = pl.DataFrame({"date": months[:10] + months[11:], "v": np.ones(23)})
    splits = CompleteWindowRatio().split(
        frame=frame,
        input_length=3,
        output_length=2,
        offset_length=0,
        ratios=(0.6, 0.0, 0.4),
        channels=("v",),
        lookback_crosses_boundary=True,
        min_windows=1,
    )
    starts = [start for name in ("train", "test") for start, _ in splits[name]]
    # 23 months with November 1998 missing: windows of 5 months avoid the gap.
    assert starts and all(start + 5 <= 10 or start >= 10 for start in starts)
    assert len(starts) <= 6 + 9
    assert any(start >= 10 for start in starts)


def test_row_continuity_keeps_windows_across_a_date_gap() -> None:
    frame = _frame(count=40, gap=15).with_columns(pl.col("date").cast(pl.Int64))
    split = {
        continuity: CompleteWindowRatio(
            config=CompleteWindowRatio.Config(continuity=continuity)
        ).split(
            frame=frame,
            input_length=5,
            output_length=3,
            offset_length=0,
            ratios=(0.6, 0.0, 0.4),
            channels=("v",),
            lookback_crosses_boundary=True,
            min_windows=1,
        )
        for continuity in ("dates", "rows")
    }
    starts = {
        continuity: [start for start, _ in windows["train"] + windows["test"]]
        for continuity, windows in split.items()
    }
    # Row 15 follows a missing date; windows holding rows 14 and 15 cross the gap.
    assert not any(start <= 14 < start + 7 for start in starts["dates"])
    assert any(start <= 14 < start + 7 for start in starts["rows"])
    assert set(starts["dates"]) < set(starts["rows"])


def test_fractional_budget_keeps_the_first_windows_and_the_full_train_scaler(
    workspace_tmp_path: Path,
) -> None:
    from fixtures.synthetic import ett_experiment, write_ett_sources

    from kairots.config.schema import Experiment
    from kairots.data.stores.Parquet import Parquet

    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = ett_experiment(
        raw_path=raw, runs_dir=workspace_tmp_path / "runs"
    ).to_dict()

    def load(
        **split: object,
    ) -> list[tuple[torch.Tensor, dict[str, list[tuple[int, int]]]]]:
        values["data"]["split"].update(split)
        experiment = Experiment.from_dict(values=values)
        _, records = Parquet(config=experiment.data.store).prepare(
            experiment=experiment
        )
        return [Parquet.load(record=record) for record in records]

    full = load()
    few = load(
        train_fraction=0.1, train_budget_from="first", train_budget_scaler="full"
    )
    for (every_values, every), (few_values, kept) in zip(full, few, strict=True):
        count = int(0.1 * len(every["train"]))
        assert count and [tuple(window) for window in kept["train"]] == [
            tuple(window) for window in every["train"][:count]
        ]
        assert [tuple(window) for window in kept["test"]] == [
            tuple(window) for window in every["test"]
        ]
        torch.testing.assert_close(few_values, every_values)
    budget_scaled = load(train_budget_scaler="budget")
    assert not torch.equal(budget_scaled[0][0], full[0][0])
    with pytest.raises(ValueError, match="not both"):
        CompleteWindowRatio.Config(train_windows=5, train_fraction=0.1)


def test_the_test_period_starts_at_the_exact_ratio() -> None:
    # 0.7 + 0.1 is 0.7999999999999999 in floating point, which cut one row early.
    splits = CompleteWindowRatio().split(
        frame=_frame(count=110).with_columns(pl.col("date").cast(pl.Int64)),
        input_length=5,
        output_length=1,
        offset_length=0,
        ratios=(0.7, 0.1, 0.2),
        channels=("v",),
        lookback_crosses_boundary=True,
        min_windows=1,
    )
    assert [splits[name][0][1] for name in ("validation", "test")] == [77, 88]
