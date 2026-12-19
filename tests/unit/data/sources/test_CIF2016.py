from pathlib import Path

import pytest

from kairots.data.sources.CIF2016 import CIF2016
from unit.data.sources.test_tsf import write_tsf


def test_cif2016_splits_by_each_series_horizon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(CIF2016, "VARIANTS", {"Monthly12": (12, 1), "Monthly6": (6, 2)})
    config = CIF2016.Config(raw_path=str(tmp_path), variant="Monthly6")
    (path,) = CIF2016.raw_files(config=config)
    long = ",".join(str(value) for value in range(30))
    write_tsf(
        path,
        series=[f"ts1:12:{long}", f"ts2:6:{long}", f"ts3:6:{long}"],
        attributes=("series_name", "horizon"),
        header=("@frequency monthly",),
    )
    source = CIF2016.load(config=config)
    assert [name for name, _ in source.clients] == ["ts2", "ts3"]
    assert source.clients[0][1].get_column("fold").to_list().count("test") == 6
    (remote,) = CIF2016.remote_files(config=config)
    assert remote.md5 == "1e3ff512e4d08849ce71138a6dda9c19"
