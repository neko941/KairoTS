"""Load hourly surface weather observations grouped by station.

Title: Benchmarking Physics-Informed Time-Series Models for Operational Global Station Weather Forecasting
Authors: Han et al.
Venue: International Conference on Machine Learning, 2026
DOI: none
Preprint: arXiv:2406.14399v4
Code: https://github.com/taohan10200/WEATHER-5K/tree/2a5f1a2f34aba98bb2c10298cdfff6c055a56cf8
ID: 4670
Family: Data > Source
Tasks: Forecasting
OpenReview: https://openreview.net/forum?id=HTlNhKxcrc
Granularity: 1 hour
Variates: 5
Clients: 5,672 stations (SoftwareX 2026)
Samples: 87,648
Span: 2014 → 2023
Download: Manual
Data note: Login-gated download; unobserved steps are filled.

Each station CSV holds hourly observations from 2014 to 2023, or 87,648 steps.
It records temperature (`TMP`, degrees C) and dew point (`DEW`, degrees C).
It also records wind direction (`WND_ANGLE`, degrees) and wind speed (`WND_RATE`, m/s).
Sea-level pressure is recorded as `SLP` in hPa.
WEATHER-5K fills unobserved steps; its `MASK` column, which flags them, is not read.
There is no automatic download: the archive is on OneDrive behind a login.
Download `WEATHER-5K.zip` (https://hkustconnect-my.sharepoint.com/:u:/g/personal/thanad_connect_ust_hk/EZGm7DP0qstElZwafr_U2YoBk5Ryt9rv7P31OqnUBZUPAA) and unzip it so the station CSVs sit under `raw_path`.
The link is from the README of https://github.com/taohan10200/WEATHER-5K.
One station is one client.
"""

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from kairots.data.kinds.Multivariate import Multivariate


@dataclass(kw_only=True)
class Weather5K(Multivariate):
    GROUP = "Weather and air"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "Weather5K"
        raw_path: str = "datasets/Weather5K/raw"
        input_channels: tuple[str, ...] = ("TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP")
        # Station file stems; empty reads every CSV under raw_path.
        stations: tuple[str, ...] = ()

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        """Raw files this source reads, known without reading them."""
        root = Path(config.raw_path)
        if config.stations:
            return [root / f"{station}.csv" for station in config.stations]
        return sorted(root.glob("*.csv"))

    @classmethod
    def load(cls, *, config: Config) -> Weather5K:
        paths = cls.raw_files(config=config)
        if not paths:
            raise FileNotFoundError(
                f"no WEATHER-5K station files in {config.raw_path}; download station "
                "CSVs from https://hkustconnect-my.sharepoint.com/:u:/g/personal/thanad_connect_ust_hk/EZGm7DP0qstElZwafr_U2YoBk5Ryt9rv7P31OqnUBZUPAA and place them "
                "there, one <station>.csv per client"
            )
        missing_files = [path for path in paths if not path.is_file()]
        if missing_files:
            raise FileNotFoundError(
                f"missing station file {missing_files[0].name} in "
                f"{config.raw_path}; download WEATHER-5K station CSVs and "
                "place them there, one <station>.csv per client"
            )
        clients = []
        for path in paths:
            frame = pl.read_csv(path, try_parse_dates=True).rename({"DATE": "date"})
            missing = {"date", *config.input_channels} - set(frame.columns)
            if missing:
                raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
            clients.append((path.stem, frame.select(["date", *config.input_channels])))
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={
                name: tuple(frame.get_column("date").to_list())
                for name, frame in clients
            },
            clients=clients,
            manifest_fields={
                "raw_files": [str(path) for path in paths],
                "frequency": "hourly",
            },
        )
