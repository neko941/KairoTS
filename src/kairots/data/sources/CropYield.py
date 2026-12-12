"""Kaggle crop yield prediction data as redistributed by XLinear: 8 channels every 5 minutes, 8,914 rows (2019-02-23 to 2019-03-25).

Seven field weather and soil channels and the crop yield `OT`, the endogenous target of XLinear's exogenous forecasting.
The file comes from the official XLinear repository (MIT license) at a pinned commit; its upstream is the Kaggle dataset `ajithdari/crop-yield-prediction`.
"""

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.Multivariate import Multivariate

# The XLinear commit that last changed its DataSets directory.
XLINEAR_DATA = (
    "https://raw.githubusercontent.com/Zaiwen/XLinear/"
    "b7c276f6372090bbbe1c332dde3ad2587c422686/DataSets"
)


@dataclass(kw_only=True)
class CropYield(Multivariate):
    GROUP = "Weather and air"
    TASKS = ("Forecasting",)
    SHA256 = "07791b331cc2c98b0bee75fe7b49fdda316158ebef09783be6f927edfd11877e"

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "CropYield"
        raw_path: str = "datasets/CropYield/raw"
        input_channels: tuple[str, ...] = (
            "Soil humidity 1",
            "Air temperature (C)",
            "Air humidity (%)",
            "Pressure (KPa)",
            "Wind speed (Km/h)",
            "Wind gust (Km/h)",
            "Wind direction (Deg)",
            "OT",
        )

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        """Raw files this source reads, known without reading them."""
        return [Path(config.raw_path) / "crop.csv"]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        """The CSV in the official XLinear repository."""
        return (
            RemoteFile(
                path="crop.csv",
                urls=(f"{XLINEAR_DATA}/crop/crop.csv",),
                sha256=cls.SHA256,
            ),
        )

    @classmethod
    def load(cls, *, config: Config) -> CropYield:
        (path,) = cls.raw_files(config=config)
        return cls(**read_xlinear_csv(path=path, config=config, frequency="5min"))


def read_xlinear_csv(
    *, path: Path, config: Multivariate.Config, frequency: str
) -> dict:
    """The fields of a source over one XLinear CSV (a `date` column and the channels)."""
    if not path.is_file():
        raise FileNotFoundError(f"{config.name} raw file does not exist: {path}")
    frame = pl.read_csv(path, try_parse_dates=True)
    missing = {"date", *config.input_channels} - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    return {
        "name": config.name,
        "input_channels": config.input_channels,
        "timestamps": {path.stem: tuple(frame.get_column("date").to_list())},
        "clients": [(path.stem, frame.select(["date", *config.input_channels]))],
        "manifest_fields": {"raw_files": [str(path)], "frequency": frequency},
    }
