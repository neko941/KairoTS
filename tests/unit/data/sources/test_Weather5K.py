from __future__ import annotations

from pathlib import Path

import pytest

HEADER = "DATE,TMP,DEW,WND_ANGLE,WND_RATE,SLP,MASK\n"
ROWS = "2014-01-01 00:00:00,1.0,0.0,90.0,2.0,1013.0,0\n2014-01-01 01:00:00,2.0,1.0,80.0,3.0,1012.0,0\n"


def test_weather5k_loads_one_client_per_station(workspace_tmp_path: Path) -> None:
    from kairots.data.sources.Weather5K import Weather5K

    (workspace_tmp_path / "01300099999.csv").write_text(HEADER + ROWS, encoding="utf-8")
    (workspace_tmp_path / "02490099999.csv").write_text(HEADER + ROWS, encoding="utf-8")
    loaded = Weather5K.load(config=Weather5K.Config(raw_path=str(workspace_tmp_path)))
    assert [name for name, _ in loaded.clients] == ["01300099999", "02490099999"]
    assert loaded.input_channels == (
        "TMP",
        "DEW",
        "WND_ANGLE",
        "WND_RATE",
        "SLP",
    )
    assert loaded.clients[0][1].height == 2


def test_weather5k_missing_station_names_the_file(
    workspace_tmp_path: Path,
) -> None:
    from kairots.data.sources.TinyWeather5K import TinyWeather5K

    with pytest.raises(FileNotFoundError, match="01300099999.csv"):
        TinyWeather5K.load(
            config=TinyWeather5K.Config(raw_path=str(workspace_tmp_path))
        )


def test_weather5k_empty_directory_names_the_download(
    workspace_tmp_path: Path,
) -> None:
    from kairots.data.sources.Weather5K import Weather5K

    with pytest.raises(FileNotFoundError, match="WEATHER-5K"):
        Weather5K.load(config=Weather5K.Config(raw_path=str(workspace_tmp_path)))


def test_tiny_weather5k_reads_exactly_the_published_station_files() -> None:
    # The digest of the TinyWeather5K file list, in its order.
    from hashlib import sha256

    from kairots.data.sources.TinyWeather5K import TinyWeather5K

    files = TinyWeather5K.raw_files(config=TinyWeather5K.Config())
    assert len(files) == 200
    assert sha256("\n".join(path.stem for path in files).encode()).hexdigest() == (
        "0c5ecd75751cdc11a63f4bf68e08b05495be9a55b17324db7dafa9912c060dc2"
    )
