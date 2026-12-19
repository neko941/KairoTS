from importlib import import_module
from pathlib import Path

import pytest

from kairots.data.sources.NN5 import NN5
from unit.data.sources.test_tsf import write_tsf


def test_nn5_declares_both_archive_versions() -> None:
    daily, missing = (
        NN5.remote_files(config=NN5.Config(variant=variant))[0]
        for variant in ("Daily", "DailyMissing")
    )
    assert daily.md5 == "b208d822caac412a881b52452467a0bb"
    assert missing.md5 == "2529489455b2d9f730fbb3c65d39df88"
    assert NN5.Config().seasonality == 7


def test_nn5_keeps_missing_days_and_holds_out_56(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(import_module("kairots.data.sources.NN5"), "SERIES", 2)
    values = ",".join(["1"] * 60 + ["?"] + ["2"] * 5)
    config = NN5.Config(raw_path=str(tmp_path), variant="DailyMissing")
    (path,) = NN5.raw_files(config=config)
    write_tsf(
        path,
        series=[f"T{index}:1996-03-18 00-00-00:{values}" for index in (1, 2)],
        header=("@frequency daily", "@horizon 56"),
    )
    source = NN5.load(config=config)
    frame = source.clients[0][1]
    assert frame.get_column("fold").to_list().count("test") == 56
    assert frame.get_column("value").is_nan().sum() == 1
    assert source.name == "NN5DailyMissing"
