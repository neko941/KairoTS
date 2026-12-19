"""Forecast an official test fold from the history before it.

TSLib M4 `last_insample_window`: test targets tile the test fold.
Validation targets tile the last `validation_windows * output_length` steps from train.
Train windows fill the rest.
Inputs may reach back across a fold boundary.
Unlike TSLib, which validates on the test set, validation is held out from train.
It is off by default (`validation_windows=0`).

`pad_input` lets an input start before the series; the view fills the missing steps with NaN.
Statistical models that read a series' whole history (`Naive2`) set `input_length` to the longest series and pad.
Train targets then start at the second step, so every window sees at least one observed value.
`last_train_window` keeps only the train window that ends at the train cut, so its input and target together hold the whole train history.
A method that fits each series itself from its whole history (`ESRNN`) reads that one window."""

from dataclasses import dataclass

import polars as pl

from kairots.data.splits.base import Strided, Window


@dataclass(kw_only=True)
class TestFold:
    @dataclass(kw_only=True)
    class Config(Window.Config, Strided.Config):
        name: str = "TestFold"
        output_length: int = 48
        validation_windows: int = 0
        min_windows: int = 1
        # Inputs may start before the series; the view fills them with NaN.
        pad_input: bool = False
        # Keep only the train window that ends where train ends.
        last_train_window: bool = False

    def __init__(self, *, config: Config | None = None) -> None:
        self.config = config or self.Config()

    def series(
        self,
        *,
        frame: pl.DataFrame,
        input_length: int,
        output_length: int,
        offset_length: int,
    ) -> dict[str, list[tuple[int, int]]]:
        folds = frame.get_column("fold").to_list()
        train_rows = folds.count("train")
        if folds[:train_rows] != ["train"] * train_rows:
            raise ValueError(
                "TestFold series needs the train fold before the test fold"
            )
        cut = train_rows - self.config.validation_windows * output_length
        size = input_length + offset_length + output_length
        offset = input_length + offset_length
        # The earliest start keeps a full input, or one observed step when padded.
        first = 1 - offset if self.config.pad_input else 0
        train = [
            (start, start + offset)
            for start in range(first, cut - size + 1, self.config.train_stride)
        ]
        if self.config.last_train_window:
            start = cut - size
            train = [(start, start + offset)] if start >= first else []
        validation = [
            (target - offset, target)
            for target in range(cut, train_rows, output_length)
            if target + output_length <= train_rows and target - offset >= first
        ]
        test = [
            (target - offset, target)
            for target in range(train_rows, len(folds), output_length)
            if target + output_length <= len(folds) and target - offset >= first
        ]
        return {"train": train, "validation": validation, "test": test}
