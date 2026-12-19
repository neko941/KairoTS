"""The M1 forecasting competition series, from the Monash archive's `.tsf` files.

Granularity: Yearly · Quarterly · Monthly
Variates: 1
Clients: 1,001 series
Download: Auto
Data note: 181 yearly, 203 quarterly, 617 monthly; the last 6/8/18 steps of each series are test.

The competition is Makridakis et al., Journal of Forecasting, 1982 (doi:10.1002/for.3980010202).
Files are the Monash Time Series Forecasting Archive's (Zenodo, CC BY 4.0), which hold out each series' last forecast horizon.
The archive publishes MD5 digests only, so the download is pinned by MD5."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from kairots.data._download import RemoteFile
from kairots.data.kinds.Collection import Collection
from kairots.data.sources import _tsf


@dataclass(kw_only=True)
class M1(Collection):
    GROUP = "Competitions"
    # variant: (Zenodo record, file stem, MD5, series, test steps, seasonality)
    VARIANTS: ClassVar[dict[str, tuple[str, str, str, int, int, int]]] = {
        "Yearly": (
            "4656193",
            "m1_yearly_dataset",
            "d503669ce264de5c7ef4226d6a5bb849",
            181,
            6,
            1,
        ),
        "Quarterly": (
            "4656154",
            "m1_quarterly_dataset",
            "36ee0360fdfdd9031f914fa167886e61",
            203,
            8,
            4,
        ),
        "Monthly": (
            "4656159",
            "m1_monthly_dataset",
            "c27eadcc5a010341b43099e424504d80",
            617,
            18,
            12,
        ),
    }

    @dataclass(kw_only=True)
    class Config(Collection.Config):
        name: str = "M1"
        variant: str = "Yearly"
        seasonality: int = 1
        raw_path: str = "datasets/M1/raw"

    @classmethod
    def _variant(cls, *, config: Config) -> tuple[str, str, str, int, int, int]:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown M1 variant {config.variant!r}")
        return cls.VARIANTS[config.variant]

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        _, stem, _, _, _, _ = cls._variant(config=config)
        return [Path(config.raw_path) / stem / f"{stem}.tsf"]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        record, stem, md5, _, _, _ = cls._variant(config=config)
        return (
            RemoteFile(
                path=f"{stem}.zip",
                urls=(_tsf.zenodo(record=record, stem=stem),),
                md5=md5,
                extract=stem,
            ),
        )

    @classmethod
    def load(cls, *, config: Config) -> M1:
        _, _, _, series_count, test_steps, seasonality = cls._variant(config=config)
        if config.seasonality != seasonality:
            raise ValueError(
                f"M1 {config.variant} seasonality is {seasonality}, "
                f"not {config.seasonality}"
            )
        (path,) = cls.raw_files(config=config)
        tsf = _tsf.read(path=path)
        if int(tsf.header.get("horizon", test_steps)) != test_steps:
            raise ValueError(f"{path.name} declares another forecast horizon")
        clients = _tsf.clients(
            tsf=tsf, test_steps=[test_steps] * len(tsf.series), name="M1"
        )
        if len(clients) != series_count:
            raise ValueError(
                f"M1 {config.variant} has {len(clients)} series; "
                f"expected {series_count}"
            )
        return cls(
            name=f"M1{config.variant}",
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "frequency": config.variant,
                "seasonality": seasonality,
                "forecast_horizon": test_steps,
                "raw_files": [str(path)],
                "series": len(clients),
                "start_timestamps": {
                    row["series_name"]: row.get("start_timestamp", "")
                    for row in tsf.rows
                },
            },
        )
