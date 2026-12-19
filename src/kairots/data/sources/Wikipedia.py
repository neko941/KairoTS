"""Kaggle Wikipedia web traffic: daily views of 145,063 Wikipedia pages, from the Monash archive.

Granularity: 1 day
Variates: 1
Clients: 145,063 series
Span: 2015-07-01 → 2017-09-10
Download: Auto
Data note: The last 59 days of each series are test; missing days are zeros, as the archive fills them.

The data are the Kaggle "Web Traffic Time Series Forecasting" competition's (2017); it has no competition paper, so this source has no paper header.
Files are the Monash Time Series Forecasting Archive's (Zenodo, CC BY 4.0), which hold out each series' last 59 days.
The archive's version with missing values is not offered yet: its digest has not been pinned.
The archive publishes MD5 digests only, so the download is pinned by MD5."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from kairots.data._download import RemoteFile
from kairots.data.kinds.Collection import Collection
from kairots.data.sources import _tsf

SERIES = 145063
TEST_STEPS = 59
SEASONALITY = 7


@dataclass(kw_only=True)
class Wikipedia(Collection):
    GROUP = "Competitions"
    # variant: (Zenodo record, file stem, MD5)
    VARIANTS: ClassVar[dict[str, tuple[str, str, str]]] = {
        "Daily": (
            "4656075",
            "kaggle_web_traffic_dataset_without_missing_values",
            "3979c892ad516989b16303fd13fa15a3",
        ),
    }

    @dataclass(kw_only=True)
    class Config(Collection.Config):
        name: str = "Wikipedia"
        variant: str = "Daily"
        seasonality: int = SEASONALITY
        raw_path: str = "datasets/Wikipedia/raw"

    @classmethod
    def _variant(cls, *, config: Config) -> tuple[str, str, str]:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown Wikipedia variant {config.variant!r}")
        return cls.VARIANTS[config.variant]

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        _, stem, _ = cls._variant(config=config)
        return [Path(config.raw_path) / stem / f"{stem}.tsf"]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        record, stem, md5 = cls._variant(config=config)
        return (
            RemoteFile(
                path=f"{stem}.zip",
                urls=(_tsf.zenodo(record=record, stem=stem),),
                md5=md5,
                extract=stem,
            ),
        )

    @classmethod
    def load(cls, *, config: Config) -> Wikipedia:
        (path,) = cls.raw_files(config=config)
        tsf = _tsf.read(path=path)
        if int(tsf.header.get("horizon", TEST_STEPS)) != TEST_STEPS:
            raise ValueError(f"{path.name} declares another forecast horizon")
        clients = _tsf.clients(
            tsf=tsf, test_steps=[TEST_STEPS] * len(tsf.series), name="Wikipedia"
        )
        if len(clients) != SERIES:
            raise ValueError(f"Wikipedia has {len(clients)} series; expected {SERIES}")
        return cls(
            name=f"Wikipedia{config.variant}",
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "frequency": "Daily",
                "seasonality": SEASONALITY,
                "forecast_horizon": TEST_STEPS,
                "raw_files": [str(path)],
                "series": len(clients),
            },
        )
