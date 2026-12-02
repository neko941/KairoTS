from __future__ import annotations

import polars as pl


def test_kfold_follows_official_chunks() -> None:
    from kairots.data.splits.KFold import KFold

    samples = pl.DataFrame({"fold": ["train"] * 10 + ["test"] * 2, "label": [0] * 12})
    splits = KFold(config=KFold.Config(test_fold=4)).split(samples=samples)
    assert splits["test"] == [8, 9]
    assert splits["validation"] == [0, 1]
    assert splits["train"] == [2, 3, 4, 5, 6, 7]
