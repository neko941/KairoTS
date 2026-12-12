from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest


def test_crop_yield_reads_the_xlinear_columns(workspace_tmp_path: Path) -> None:
    from kairots.data.sources.CropYield import CropYield

    config = CropYield.Config(raw_path=str(workspace_tmp_path))
    header = ",".join(["date", *config.input_channels])
    (workspace_tmp_path / "crop.csv").write_text(
        f"{header}\n2019-02-23 00:00:00,1,2,3,4,5,6,7,8\n"
    )
    source = CropYield.load(config=config)
    assert source.input_channels[-1] == "OT" and len(source.input_channels) == 8
    assert source.clients[0][1].height == 1
    assert source.clients[0][1].schema["date"] == pl.Datetime("us")


@pytest.mark.parametrize("variant", ["409215", "425012"])
def test_dissolved_oxygen_takes_each_station_channels(
    workspace_tmp_path: Path, variant: str
) -> None:
    from kairots.data.sources.DissolvedOxygen import DissolvedOxygen

    config = DissolvedOxygen.Config(raw_path=str(workspace_tmp_path), variant=variant)
    assert config.input_channels == DissolvedOxygen.CHANNELS[variant]
    header = ",".join(["date", *config.input_channels])
    (workspace_tmp_path / f"do_{variant}.csv").write_text(
        f"{header}\n2023-03-13 10:00:00,1,2,3,4,5,6,7\n"
    )
    source = DissolvedOxygen.load(config=config)
    assert source.input_channels[-1] == "OT"
    assert source.clients[0][1].height == 1


def test_dissolved_oxygen_rejects_an_unknown_station() -> None:
    from kairots.data.sources.DissolvedOxygen import DissolvedOxygen

    with pytest.raises(ValueError):
        DissolvedOxygen.Config(variant="000000")
