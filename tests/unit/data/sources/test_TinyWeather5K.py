from __future__ import annotations

from pathlib import Path


def test_tiny_weather5k_reads_its_200_stations_from_the_full_set(
    workspace_tmp_path: Path,
) -> None:
    from kairots.data.sources.TinyWeather5K import STATIONS, TinyWeather5K

    files = TinyWeather5K.raw_files(
        config=TinyWeather5K.Config(raw_path=str(workspace_tmp_path))
    )
    assert len(set(STATIONS)) == 200
    assert [path.name for path in files][:2] == ["01300099999.csv", "02490099999.csv"]
    assert all(path.parent == workspace_tmp_path for path in files)
