"""NN5 forecasting competition: daily cash withdrawals at 111 UK cash machines, from the Monash archive.

Granularity: 1 day
Variates: 1
Clients: 111 series
Download: Auto
Data note: The last 56 days of each series are test; `Daily` fills missing days, `DailyMissing` keeps them as NaN.

The NN5 competition (2008) was run by Crone at Lancaster University; it has no competition paper, so this source has no paper header.
Files are the Monash Time Series Forecasting Archive's (Zenodo, CC BY 4.0), which hold out each series' last 56 days.
In `Daily`, the archive replaces a missing day by the median of the same weekday over the whole series.
The archive publishes MD5 digests only, so the download is pinned by MD5."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from kairots.data._download import RemoteFile
from kairots.data.kinds.Collection import Collection
from kairots.data.sources import _tsf

SERIES = 111
TEST_STEPS = 56
SEASONALITY = 7


@dataclass(kw_only=True)
class NN5(Collection):
    GROUP = "Competitions"
    # variant: (Zenodo record, file stem, MD5)
    VARIANTS: ClassVar[dict[str, tuple[str, str, str]]] = {
        "Daily": (
            "4656117",
            "nn5_daily_dataset_without_missing_values",
            "b208d822caac412a881b52452467a0bb",
        ),
        "DailyMissing": (
            "4656110",
            "nn5_daily_dataset_with_missing_values",
            "2529489455b2d9f730fbb3c65d39df88",
        ),
    }

    @dataclass(kw_only=True)
    class Config(Collection.Config):
        name: str = "NN5"
        variant: str = "Daily"
        seasonality: int = SEASONALITY
        raw_path: str = "datasets/NN5/raw"

    @classmethod
    def _variant(cls, *, config: Config) -> tuple[str, str, str]:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown NN5 variant {config.variant!r}")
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
    def load(cls, *, config: Config) -> NN5:
        (path,) = cls.raw_files(config=config)
        tsf = _tsf.read(path=path)
        if int(tsf.header.get("horizon", TEST_STEPS)) != TEST_STEPS:
            raise ValueError(f"{path.name} declares another forecast horizon")
        clients = _tsf.clients(
            tsf=tsf, test_steps=[TEST_STEPS] * len(tsf.series), name="NN5"
        )
        if len(clients) != SERIES:
            raise ValueError(f"NN5 has {len(clients)} series; expected {SERIES}")
        return cls(
            name=f"NN5{config.variant}",
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "frequency": "Daily",
                "seasonality": SEASONALITY,
                "forecast_horizon": TEST_STEPS,
                "raw_files": [str(path)],
                "series": len(clients),
                "start_timestamps": {
                    row["series_name"]: row.get("start_timestamp", "")
                    for row in tsf.rows
                },
            },
        )
