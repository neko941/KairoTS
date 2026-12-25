from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from kairots.__main__ import overlay
from kairots.config.schema import Experiment
from kairots.data.combined.ColumnConcat import ColumnConcat
from kairots.data.kinds.base import Source


def _stations(*, root: Path) -> Path:
    """Two WEATHER-5K-shaped stations; station b lacks 02:00 and is stored reversed."""
    root.mkdir()
    for station, base, dates in (
        ("a", 10.0, ["00", "01", "02"]),
        ("b", 20.0, ["01", "00"]),
    ):
        count = len(dates)
        pl.DataFrame(
            {
                "DATE": [f"2014-01-01 {hour}:00:00" for hour in dates],
                "TMP": [base + int(hour) for hour in dates],
                "DEW": [1.0] * count,
                "WND_ANGLE": [90.0] * count,
                "WND_RATE": [3.0] * count,
                "SLP": [1000.0] * count,
                "MASK": ["[1 1 1 1 1]"] * count,
            }
        ).write_csv(root / f"{station}.csv")
    return root


def _load(*, source: dict[str, Any], combine: dict[str, Any]) -> Source:
    """Read through the config, and check the names it promises are the ones loaded."""
    data = Experiment.from_dict(
        values={"data": {"source": {**source, "combine": combine}}}
    ).data
    loaded = data.load()
    assert data.input_channels == loaded.input_channels
    return loaded


def test_row_concat_splits_each_channel_into_a_univariate_client(
    workspace_tmp_path: Path,
) -> None:
    raw = _stations(root=workspace_tmp_path / "Weather5K")
    source = {"name": "Weather5K", "raw_path": str(raw)}
    loaded = _load(
        source=source, combine={"name": "RowConcat", "channels": ["TMP", "SLP"]}
    )
    assert [name for name, _ in loaded.clients] == [
        "Weather5K/a/TMP",
        "Weather5K/a/SLP",
        "Weather5K/b/TMP",
        "Weather5K/b/SLP",
    ]
    assert all(frame.columns == ["date", "value"] for _, frame in loaded.clients)
    assert loaded.clients[0][1]["value"].to_list() == [10.0, 11.0, 12.0]
    assert loaded.clients[2][1]["value"].to_list() == [21.0, 20.0]
    with pytest.raises(ValueError, match="no channels"):
        _load(source=source, combine={"name": "RowConcat", "channels": ["rain"]})


def test_column_concat_joins_clients_on_shared_dates(workspace_tmp_path: Path) -> None:
    raw = _stations(root=workspace_tmp_path / "Weather5K")
    source = {"name": "Weather5K", "raw_path": str(raw)}
    channels = ("TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP")
    names = [f"{station}/{channel}" for station in "ab" for channel in channels]
    ((name, frame),) = _load(
        source=source, combine={"name": "ColumnConcat", "input_channels": names}
    ).clients
    assert name == "Weather5K" and frame.columns == ["date", *names]
    # Only the dates both stations have, in time order, each station's own values.
    assert frame["date"].dt.hour().to_list() == [0, 1]
    assert frame["a/TMP"].to_list() == [10.0, 11.0]
    assert frame["b/TMP"].to_list() == [20.0, 21.0]
    with pytest.raises(ValueError, match="differ from input_channels"):
        _load(
            source=source, combine={"name": "ColumnConcat", "input_channels": names[:5]}
        )


def test_feature_join_matches_keyed_ground_truth(workspace_tmp_path: Path) -> None:
    ett = workspace_tmp_path / "ETDataset"
    (ett / "ETTh1").mkdir(parents=True)
    pl.DataFrame(
        {
            "date": [f"2016-07-01 0{hour}:00:00" for hour in range(4)],
            "OT": [0.0, 1.0, 2.0, 3.0],
        }
    ).write_csv(ett / "ETTh1" / "ETTh1.csv")
    electricity = workspace_tmp_path / "Electricity"
    electricity.mkdir()

    def write(*, hours: list[int]) -> None:
        pl.DataFrame(
            {
                "date": [f"2016-07-01 0{hour}:00:00" for hour in hours],
                "OT": [100.0 + hour for hour in hours],
            }
        ).write_csv(electricity / "electricity.csv")

    # Reordered, 02:00 missing, 05:00 unmatched.
    write(hours=[3, 1, 0, 5])
    source = {
        "name": "ETDataset",
        "variant": "ETTh1",
        "raw_path": str(ett),
        "input_channels": ["OT"],
    }
    other = {
        "name": "Electricity",
        "raw_path": str(electricity),
        "input_channels": ["OT"],
    }
    combine = {"name": "FeatureJoin", "join_with": [other]}
    ((name, frame),) = _load(source=source, combine=combine).clients
    assert name == "FeatureJoin"
    assert frame.columns == ["date", "ETDataset/OT", "Electricity/OT"]
    assert frame["date"].dt.hour().to_list() == [0, 1, 3]
    assert frame["ETDataset/OT"].to_list() == [0.0, 1.0, 3.0]
    assert frame["Electricity/OT"].to_list() == [100.0, 101.0, 103.0]
    write(hours=[0, 1, 1])
    with pytest.raises(ValueError, match="duplicate dates"):
        _load(source=source, combine=combine)
    with pytest.raises(ValueError, match="join each dataset once"):
        _load(source=source, combine={"name": "FeatureJoin", "join_with": [source]})


def test_combine_is_a_source_setting(workspace_tmp_path: Path) -> None:
    def build(*, combine: Any, **values: Any) -> Experiment:
        return Experiment.from_dict(
            values={"data": {"source": {"combine": combine}}, **values}
        )

    # The short form is the object with only a name.
    short = build(combine="RowConcat")
    assert short == build(combine={"name": "RowConcat"})
    assert Experiment.from_dict(values=short.to_dict()) == short
    # A group can switch the shared setting off.
    grouped = build(
        combine="RowConcat", groups=[{"data": {"source": {"combine": None}}}, {}]
    )
    channels = [len(group.data.input_channels) for group in grouped.groups]
    assert channels == [7, 1]
    # FedTREND needs univariate clients: RowConcat gives them, FeatureJoin does not.
    build(combine="RowConcat", strategy={"name": "FedTREND"})
    with pytest.raises(ValueError, match="not 'FeatureJoin'"):
        build(combine="FeatureJoin", strategy={"name": "FedTREND"})
    with pytest.raises(ValueError, match="cannot have its own combine"):
        build(
            combine={
                "name": "FeatureJoin",
                "join_with": [{"name": "Electricity", "combine": "RowConcat"}],
            }
        )
    config = workspace_tmp_path / "short.json"
    config.write_text(
        json.dumps({"data": {"source": {"combine": "RowConcat"}}}), encoding="utf-8"
    )
    chosen = overlay(
        path=str(config), arguments=["--data.source.combine.channels", '["OT"]']
    )
    assert chosen.data.source.combine.name == "RowConcat"
    assert tuple(chosen.data.source.combine.channels) == ("OT",)


def test_joined_clients_need_unique_dates() -> None:
    dates = [datetime(2016, 7, 1), datetime(2016, 7, 1)]
    frame = pl.DataFrame({"date": dates, "x": [1.0, 2.0]})
    loaded: Any = SimpleNamespace(
        name="Toy", input_channels=("x",), clients=[("a", frame)], manifest_fields={}
    )
    with pytest.raises(ValueError, match="Toy client a has duplicate dates"):
        ColumnConcat.apply(
            config=ColumnConcat.Config(input_channels=("a/x",)),
            source=None,
            loaded=loaded,
        )
