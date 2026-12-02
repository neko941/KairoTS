from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest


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


def test_row_concat_splits_each_channel_into_a_univariate_client(
    workspace_tmp_path: Path,
) -> None:
    from kairots.data.sources.combined.RowConcat import RowConcat

    raw = _stations(root=workspace_tmp_path / "Weather5K")
    config = RowConcat.Config(
        member="Weather5K", raw_path=str(raw), channels=("TMP", "SLP")
    )
    source = RowConcat.load(config=config)
    assert [name for name, _ in source.clients] == [
        "Weather5K/a/TMP",
        "Weather5K/a/SLP",
        "Weather5K/b/TMP",
        "Weather5K/b/SLP",
    ]
    assert all(frame.columns == ["date", "value"] for _, frame in source.clients)
    assert source.clients[0][1]["value"].to_list() == [10.0, 11.0, 12.0]
    assert source.clients[2][1]["value"].to_list() == [21.0, 20.0]
    with pytest.raises(ValueError, match="no channels"):
        RowConcat.load(
            config=RowConcat.Config(
                member="Weather5K", raw_path=str(raw), channels=("rain",)
            )
        )


def test_column_concat_joins_clients_on_shared_dates(workspace_tmp_path: Path) -> None:
    from kairots.data.sources.combined.ColumnConcat import ColumnConcat

    raw = _stations(root=workspace_tmp_path / "Weather5K")
    channels = ("TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP")
    names = tuple(f"{station}/{channel}" for station in "ab" for channel in channels)
    source = ColumnConcat.load(
        config=ColumnConcat.Config(
            member="Weather5K", raw_path=str(raw), input_channels=names
        )
    )
    ((name, frame),) = source.clients
    assert name == "Weather5K" and frame.columns == ["date", *names]
    # Only the dates both stations have, in time order, each station's own values.
    assert frame["date"].dt.hour().to_list() == [0, 1]
    assert frame["a/TMP"].to_list() == [10.0, 11.0]
    assert frame["b/TMP"].to_list() == [20.0, 21.0]
    with pytest.raises(ValueError, match="differ from input_channels"):
        ColumnConcat.load(
            config=ColumnConcat.Config(
                member="Weather5K", raw_path=str(raw), input_channels=names[:5]
            )
        )


def test_feature_join_matches_keyed_ground_truth(workspace_tmp_path: Path) -> None:
    from kairots.data.sources.combined.FeatureJoin import FeatureJoin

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
    config = FeatureJoin.Config(
        members=("ETDataset", "Electricity"),
        member_variants=("ETTh1", None),
        raw_paths=(str(ett), str(electricity)),
        input_channels=("ETDataset/OT", "Electricity/OT"),
    )
    ((name, frame),) = FeatureJoin.load(config=config).clients
    assert name == "FeatureJoin"
    assert frame.columns == ["date", "ETDataset/OT", "Electricity/OT"]
    assert frame["date"].dt.hour().to_list() == [0, 1, 3]
    assert frame["ETDataset/OT"].to_list() == [0.0, 1.0, 3.0]
    assert frame["Electricity/OT"].to_list() == [100.0, 101.0, 103.0]
    write(hours=[0, 1, 1])
    with pytest.raises(ValueError, match="duplicate dates"):
        FeatureJoin.load(config=config)
    with pytest.raises(ValueError, match="no channel of Electricity"):
        FeatureJoin.load(
            config=FeatureJoin.Config(
                raw_paths=config.raw_paths, input_channels=("ETDataset/OT",)
            )
        )
