import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from kairots.data.sources.MSL import MSL
from kairots.data.sources.PSM import PSM
from kairots.data.sources.SMAP import SMAP
from kairots.data.sources.SWaT import SWaT


def _check(frame: pl.DataFrame, *, train: int, test: int, anomalies: int) -> None:
    assert frame.get_column("fold").to_list() == ["train"] * train + ["test"] * test
    assert frame.get_column("label").head(train).sum() == 0
    assert frame.get_column("label").sum() == anomalies


@pytest.mark.parametrize(("source", "channels"), [(MSL, 55), (SMAP, 25)])
def test_npy_sources_join_train_and_test(
    tmp_path: Path, source: type, channels: int
) -> None:
    prefix = source.__name__
    np.save(tmp_path / f"{prefix}_train.npy", np.ones((4, channels)))
    np.save(tmp_path / f"{prefix}_test.npy", np.zeros((3, channels)))
    np.save(tmp_path / f"{prefix}_test_label.npy", np.array([False, True, True]))
    loaded = source.load(config=source.Config(raw_path=str(tmp_path)))
    (_, frame) = loaded.clients[0]
    _check(frame, train=4, test=3, anomalies=2)
    assert frame.width == 3 + channels


def test_a_channel_subset_keeps_the_fits_first_channel(tmp_path: Path) -> None:
    train = np.arange(4 * 55, dtype=float).reshape(4, 55)
    np.save(tmp_path / "MSL_train.npy", train)
    np.save(tmp_path / "MSL_test.npy", np.zeros((2, 55)))
    np.save(tmp_path / "MSL_test_label.npy", np.zeros(2, dtype=bool))
    config = MSL.Config(raw_path=str(tmp_path), input_channels=("channel_00",))
    (_, frame) = MSL.load(config=config).clients[0]
    assert frame.get_column("channel_00").head(4).to_list() == [0, 55, 110, 165]
    with pytest.raises(ValueError, match="unknown channels"):
        MSL.load(config=MSL.Config(raw_path=str(tmp_path), input_channels=("x",)))


def test_psm_reads_csvs_and_zeroes_missing_values(tmp_path: Path) -> None:
    columns = ["timestamp_(min)", *(f"feature_{index}" for index in range(25))]
    values = {name: [1.0, None] for name in columns}
    pl.DataFrame(values).write_csv(tmp_path / "train.csv")
    pl.DataFrame({name: [2.0, 2.0, 2.0] for name in columns}).write_csv(
        tmp_path / "test.csv"
    )
    pl.DataFrame({"timestamp_(min)": [0.0, 1.0, 2.0], "label": [0, 1, 0]}).write_csv(
        tmp_path / "test_label.csv"
    )
    (_, frame) = PSM.load(config=PSM.Config(raw_path=str(tmp_path))).clients[0]
    _check(frame, train=2, test=3, anomalies=1)
    assert frame.get_column("feature_0").to_list() == [1, 0, 2, 2, 2]


def test_swat_takes_the_last_column_as_label(tmp_path: Path) -> None:
    header = [f" c{index}" for index in range(51)] + ["Normal/Attack"]
    rows = np.ones((2, 52))
    rows[:, -1] = 0
    pl.DataFrame(rows, schema=header).write_csv(tmp_path / "swat_train2.csv")
    rows = np.full((3, 52), 2.0)
    rows[:, -1] = [0, 1, 1]
    pl.DataFrame(rows, schema=header).write_csv(tmp_path / "swat2.csv")
    (_, frame) = SWaT.load(config=SWaT.Config(raw_path=str(tmp_path))).clients[0]
    _check(frame, train=2, test=3, anomalies=2)
    assert frame.get_column("FIT101").to_list() == [1, 1, 2, 2, 2]
    assert "Normal/Attack" not in frame.columns


@pytest.mark.parametrize("source", [MSL, SMAP, PSM, SWaT])
def test_sources_pin_tslib_files(source: type) -> None:
    remote = source.remote_files(config=source.Config())
    assert remote and all(len(file.sha256) == 64 for file in remote)
    assert all("Time-Series-Library" in file.urls[-1] for file in remote)


@pytest.mark.parametrize(("source", "count"), [(MSL, 27), (SMAP, 53)])
def test_entities_cut_the_joined_arrays(
    tmp_path: Path, source: type, count: int
) -> None:
    lengths = sys.modules[source.__module__].ENTITIES
    train, test = (sum(row[part] for row in lengths) for part in (1, 2))
    channels = len(source.Config().input_channels)
    prefix = source.__name__
    # Every value is its own row number, so a wrong cut shows.
    for name, rows in (("train", train), ("test", test)):
        values = np.repeat(np.arange(rows, dtype=np.float32)[:, None], channels, axis=1)
        np.save(tmp_path / f"{prefix}_{name}.npy", values)
    np.save(tmp_path / f"{prefix}_test_label.npy", np.zeros(test))
    options = {"raw_path": str(tmp_path), "input_channels": ("channel_00",)}
    clients = source.load(config=source.Config(entities=True, **options)).clients
    assert len(clients) == count
    second = clients[1][1]
    assert second.get_column("channel_00")[0] == lengths[0][1]
    assert second.filter(fold="test").get_column("channel_00")[0] == lengths[0][2]
    scaled = source.load(
        config=source.Config(entities=True, scale_files=True, **options)
    ).clients[1][1]
    for fold in ("train", "test"):
        column = scaled.filter(fold=fold).get_column("channel_00")
        assert (column.min(), column.max()) == (0, 1)
