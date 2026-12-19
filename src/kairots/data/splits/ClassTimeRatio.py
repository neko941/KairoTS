"""Cut each class's samples by time inside every client: earliest to train, latest to test.

For panel data whose samples are stored in recording order (HAR windows), so a test fold is the end of each activity, not the end of the recording.
Within one client and one class, samples keep their local order, which is their time order.
The last `test_ratio` of them (floored, at least one) is test.
When `validation_ratio` is set, the `validation_ratio` before it is validation (floored).
`gap` samples are dropped at each cut, so a window next to the cut, which may overlap it, never trains.
A cut drops its gap only while train keeps a sample.
A class with fewer than two samples stays in train.
The rule has no randomness: the same data always give the same folds; training batches are still shuffled by the view.

Samples the source marks `test` or `validation` (held-out subjects) keep that fold.
`ignore_folds` cuts them too, so a source's own subject split (UCI-HAR) becomes a per-client split."""

import math
from dataclasses import dataclass

import polars as pl

from kairots.data.splits.base import Minimum


@dataclass(kw_only=True)
class ClassTimeRatio:
    @dataclass(kw_only=True)
    class Config(Minimum.Config):
        name: str = "ClassTimeRatio"
        test_ratio: float = 0.2
        validation_ratio: float = 0.0
        gap: int = 1
        ignore_folds: bool = False
        min_windows: int = 1

        def __post_init__(self) -> None:
            if not 0 < self.test_ratio < 1 or not 0 <= self.validation_ratio < 1:
                raise ValueError("ClassTimeRatio ratios must lie in [0, 1)")
            if self.test_ratio + self.validation_ratio >= 1:
                raise ValueError("ClassTimeRatio leaves no train share")
            if self.gap < 0:
                raise ValueError("ClassTimeRatio gap must be >= 0")

    def __init__(self, *, config: Config | None = None) -> None:
        self.config = config or self.Config()

    def split(self, *, samples: pl.DataFrame) -> dict[str, list[int]]:
        """Map each split to local sample indexes (row positions in `samples`)."""
        folds = samples.get_column("fold").to_list()
        labels = samples.get_column("label").to_list()
        result: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
        pool: list[int] = []
        for index, fold in enumerate(folds):
            if fold == "train" or self.config.ignore_folds:
                pool.append(index)
            else:
                result[fold].append(index)
        for label in sorted({labels[index] for index in pool}):
            members = [index for index in pool if labels[index] == label]
            for name, part in self._cut(members=members).items():
                result[name] += part
        return {name: sorted(indexes) for name, indexes in result.items()}

    def series(self, **_: object) -> dict[str, list[tuple[int, int]]]:
        raise ValueError("ClassTimeRatio splits labeled panel samples, not series")

    def _cut(self, *, members: list[int]) -> dict[str, list[int]]:
        """Train, validation and test of one class's time-ordered samples."""
        count = len(members)
        if count < 2:
            return {"train": members, "validation": [], "test": []}
        test_count = max(1, math.floor(count * self.config.test_ratio + 1e-9))
        validation_count = math.floor(count * self.config.validation_ratio + 1e-9)
        end = count - test_count
        test = members[end:]
        end = self._drop(end=end)
        validation: list[int] = []
        if validation_count and end - validation_count >= 1:
            validation = members[end - validation_count : end]
            end = self._drop(end=end - validation_count)
        return {"train": members[:end], "validation": validation, "test": test}

    def _drop(self, *, end: int) -> int:
        """Move a cut back by `gap` samples while train keeps at least one."""
        return end - self.config.gap if end - self.config.gap >= 1 else end
