from __future__ import annotations

from pathlib import Path


def test_jena_weather_renames_unit_headers_and_drops_repeated_dates(
    workspace_tmp_path: Path,
) -> None:
    from kairots.data.sources.JenaWeather import JenaWeather

    channels = JenaWeather.Config().input_channels
    units = {"max_wv": "max. wv (m/s)", "SWDR": "SWDR (W/m\xb2)"}
    headers = [units.get(channel, f"{channel} (unit)") for channel in channels]
    rows = [
        "2020-01-01 00:10:00",
        "2020-01-01 00:20:00",
        "2020-01-01 00:20:00",
        "2020-01-01 00:30:00",
    ]
    lines = [",".join(["date", *headers])]
    lines += [",".join([date] + ["1.0"] * len(headers)) for date in rows]
    raw = workspace_tmp_path / "JenaWeather"
    raw.mkdir()
    # Latin-1 like TSLib's file, so the unit byte is not valid UTF-8.
    (raw / "weather.csv").write_bytes(("\n".join(lines) + "\n").encode("latin-1"))
    source = JenaWeather.load(config=JenaWeather.Config(raw_path=str(raw)))
    ((name, frame),) = source.clients
    assert name == "weather"
    assert frame.columns == ["date", *channels]
    assert frame.height == 3
    kept = JenaWeather.load(
        config=JenaWeather.Config(raw_path=str(raw), repeated_dates="keep")
    )
    assert kept.clients[0][1].height == 4
