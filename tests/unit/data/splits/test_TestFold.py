from __future__ import annotations

import polars as pl


def test_test_fold_forecasts_the_official_fold_from_earlier_history() -> None:
    from kairots.data.splits.TestFold import TestFold

    frame = pl.DataFrame({"date": range(20), "fold": ["train"] * 16 + ["test"] * 4})
    splits = TestFold(
        config=TestFold.Config(
            input_length=4, output_length=2, validation_windows=1, train_stride=1
        )
    ).series(frame=frame, input_length=4, output_length=2, offset_length=0)
    assert splits["test"] == [(12, 16), (14, 18)]
    assert splits["validation"] == [(10, 14)]
    assert splits["train"] and all(target + 2 <= 14 for _, target in splits["train"])
    assert splits["train"][-1] == (8, 12)
