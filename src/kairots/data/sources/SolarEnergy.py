"""Load ten-minute solar power measurements across photovoltaic plants.

Title: Modeling Long- and Short-Term Temporal Patterns with Deep Neural Networks
Authors: Lai et al.
Venue: International ACM SIGIR Conference on Research and Development in Information Retrieval, 2018
DOI: none
Preprint: arXiv:1703.07015v3
Code: none
ID: 1
Family: Data > Source
Tasks: Forecasting
Granularity: 10 min
Variates: 137
Clients: 1 file, or 137 with RowConcat
Samples: 52,560
CV: 1.46±0.04 (SoftwareX 2026)
Span: 2006
Download: Auto

Power output of 137 photovoltaic plants in Alabama in 2006, sampled every 10 minutes.
It has 52,560 steps.
The file is LSTNet's `solar_AL.txt.gz`: a headerless CSV with one column per plant and no dates.
The channels are the plant indices `0` to `136`; dates start at 2006-01-01 00:00.
One file is one multivariate client; `RowConcat` gives one univariate client per plant.
"""

import gzip
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.Multivariate import Multivariate

REVISION = "7f402f185cc2435b5e66aed13a3b560ed142e023"
URL = (
    "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/"
    f"{REVISION}/solar-energy/solar_AL.txt.gz"
)
SHA256 = "1ae9329c3e1032acbb8dd080bfc397c44507006812a715d2788f172820489a1c"
PLANTS = 137


@dataclass(kw_only=True)
class SolarEnergy(Multivariate):
    GROUP = "Energy"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "SolarEnergy"
        raw_path: str = "datasets/SolarEnergy/raw"
        input_channels: tuple[str, ...] = tuple(str(index) for index in range(PLANTS))

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        """Raw files this source reads, known without reading them."""
        return [Path(config.raw_path) / "solar_AL.txt.gz"]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        """LSTNet's solar file, pinned to a commit of its data repository."""
        return (RemoteFile(path="solar_AL.txt.gz", urls=(URL,), sha256=SHA256),)

    @classmethod
    def load(cls, *, config: Config) -> SolarEnergy:
        (path,) = cls.raw_files(config=config)
        if not path.is_file():
            raise FileNotFoundError(f"SolarEnergy raw file does not exist: {path}")
        with gzip.open(path, "rb") as file:
            values = pl.read_csv(
                file.read(),
                has_header=False,
                new_columns=[str(index) for index in range(PLANTS)],
            )
        start = datetime(2006, 1, 1)
        dates = [start + timedelta(minutes=10 * step) for step in range(values.height)]
        frame = values.with_columns(pl.Series("date", dates))
        missing = set(config.input_channels) - set(values.columns)
        if missing:
            raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
        name = "solar_AL"
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={name: tuple(dates)},
            clients=[(name, frame.select(["date", *config.input_channels]))],
            manifest_fields={"raw_files": [str(path)], "frequency": "10-minute"},
        )
