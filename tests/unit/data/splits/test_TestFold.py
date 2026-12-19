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


def test_test_fold_pads_inputs_before_a_short_series() -> None:
    import torch

    from kairots.data.splits.TestFold import TestFold
    from kairots.data.views.Offline import Offline

    frame = pl.DataFrame({"date": range(6), "fold": ["train"] * 4 + ["test"] * 2})
    config = TestFold.Config(
        input_length=8, output_length=2, train_stride=2, pad_input=True
    )
    splits = TestFold(config=config).series(
        frame=frame, input_length=8, output_length=2, offset_length=0
    )
    assert splits["test"] == [(-4, 4)]
    # Every padded train input still sees at least one observed step.
    assert splits["train"] == [(-7, 1)]
    unpadded = TestFold(config=TestFold.Config(input_length=8, output_length=2))
    assert (
        unpadded.series(frame=frame, input_length=8, output_length=2, offset_length=0)[
            "test"
        ]
        == []
    )
    values = torch.arange(6, dtype=torch.float32)[:, None]
    ((batch_x, batch_y),) = Offline(config=Offline.Config()).batches(
        values=values,
        windows=splits["test"],
        input_length=8,
        output_length=2,
        offset_length=0,
        batch_size=4,
        shuffle=False,
        generator=torch.Generator(),
    )
    assert batch_x[0, :4, 0].isnan().all()
    assert batch_x[0, 4:, 0].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert batch_y[0, :, 0].tolist() == [4.0, 5.0]


def test_test_fold_last_train_window_ends_at_the_train_cut() -> None:
    from kairots.data.splits.TestFold import TestFold

    frame = pl.DataFrame({"date": range(9), "fold": ["train"] * 7 + ["test"] * 2})
    config = TestFold.Config(
        input_length=8, output_length=2, pad_input=True, last_train_window=True
    )
    splits = TestFold(config=config).series(
        frame=frame, input_length=8, output_length=2, offset_length=0
    )
    # Input and target together cover train rows 0..6, NaN-padded before row 0.
    assert splits["train"] == [(-3, 5)]
    assert splits["test"] == [(-1, 7)]
