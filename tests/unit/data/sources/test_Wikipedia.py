from importlib import import_module
from pathlib import Path

import pytest

from kairots.data.sources.Wikipedia import Wikipedia
from unit.data.sources.test_tsf import write_tsf


def test_wikipedia_holds_out_59_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(import_module("kairots.data.sources.Wikipedia"), "SERIES", 1)
    config = Wikipedia.Config(raw_path=str(tmp_path))
    (path,) = Wikipedia.raw_files(config=config)
    write_tsf(
        path,
        series=["Page_en:2015-07-01 00-00-00:" + ",".join(["3"] * 70)],
        header=("@frequency daily", "@horizon 59"),
    )
    source = Wikipedia.load(config=config)
    assert source.clients[0][1].get_column("fold").to_list().count("test") == 59
    (remote,) = Wikipedia.remote_files(config=config)
    assert remote.md5 == "3979c892ad516989b16303fd13fa15a3"
