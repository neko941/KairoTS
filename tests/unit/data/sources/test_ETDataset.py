from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from kairots.data.sources.ETDataset import ETDataset


@pytest.mark.parametrize(
    ("variant", "frequency"),
    (
        ("ETTh1", "hourly"),
        ("ETTh2", "hourly"),
        ("ETTm1", "15min"),
        ("ETTm2", "15min"),
    ),
)
def test_etdataset_loads_configured_variant(
    tmp_path: Path, variant: str, frequency: str
) -> None:
    directory = tmp_path / variant
    directory.mkdir()
    path = directory / f"{variant}.csv"
    pl.DataFrame(
        {
            "date": [datetime(2016, 7, 1), datetime(2016, 7, 1, 1)],
            "OT": [1.0, 2.0],
        }
    ).write_csv(path)

    source = ETDataset.load(
        config=ETDataset.Config(
            raw_path=str(tmp_path), input_channels=("OT",), variant=variant
        )
    )

    assert source.name == variant
    assert source.manifest_fields["frequency"] == frequency
    assert source.clients[0][1]["OT"].to_list() == [1.0, 2.0]


def test_etdataset_rejects_unknown_variant() -> None:
    with pytest.raises(ValueError, match="unknown ETDataset variant"):
        ETDataset.raw_files(config=ETDataset.Config(variant="ETTx1"))


def test_hourly_variant_combines_both_members_and_keeps_raw_root(
    tmp_path: Path,
) -> None:
    for variant in ("ETTh1", "ETTh2"):
        directory = tmp_path / variant
        directory.mkdir()
        pl.DataFrame(
            {
                "date": [datetime(2016, 7, 1)],
                "OT": [1.0 if variant == "ETTh1" else 2.0],
            }
        ).write_csv(directory / f"{variant}.csv")

    config = ETDataset.Config(raw_path=str(tmp_path), input_channels=("OT",))
    source = ETDataset.load(config=config)

    assert source.name == "ETDatasetHour"
    assert [name for name, _ in source.clients] == ["ETTh1/ETTh1", "ETTh2/ETTh2"]
    assert ETDataset.raw_files(config=config) == [
        tmp_path / "ETTh1" / "ETTh1.csv",
        tmp_path / "ETTh2" / "ETTh2.csv",
    ]
