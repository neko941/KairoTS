"""CIF 2016 forecasting competition: 72 monthly banking series, from the Monash archive.

Granularity: 1 month
Variates: 1
Clients: 72 series
Download: Auto
Data note: 24 real and 48 artificial series; `Monthly12` holds the 57 with a 12-step horizon, `Monthly6` the 15 with a 6-step one.

The competition results are Štěpnička and Burda, FUZZ-IEEE 2017 (doi:10.1109/FUZZ-IEEE.2017.8015455).
Files are the Monash Time Series Forecasting Archive's (Zenodo, CC BY 4.0), which hold out each series' own horizon.
The two horizons are separate variants because one run forecasts one fixed `output_length`.
The archive publishes MD5 digests only, so the download is pinned by MD5."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from kairots.data._download import RemoteFile
from kairots.data.kinds.Collection import Collection
from kairots.data.sources import _tsf

RECORD = "4656042"
STEM = "cif_2016_dataset"
MD5 = "1e3ff512e4d08849ce71138a6dda9c19"
SEASONALITY = 12


@dataclass(kw_only=True)
class CIF2016(Collection):
    GROUP = "Competitions"
    # variant: (test steps, series)
    VARIANTS: ClassVar[dict[str, tuple[int, int]]] = {
        "Monthly12": (12, 57),
        "Monthly6": (6, 15),
    }

    @dataclass(kw_only=True)
    class Config(Collection.Config):
        name: str = "CIF2016"
        variant: str = "Monthly12"
        seasonality: int = SEASONALITY
        raw_path: str = "datasets/CIF2016/raw"

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [Path(config.raw_path) / STEM / f"{STEM}.tsf"]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return (
            RemoteFile(
                path=f"{STEM}.zip",
                urls=(_tsf.zenodo(record=RECORD, stem=STEM),),
                md5=MD5,
                extract=STEM,
            ),
        )

    @classmethod
    def load(cls, *, config: Config) -> CIF2016:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown CIF2016 variant {config.variant!r}")
        test_steps, series_count = cls.VARIANTS[config.variant]
        (path,) = cls.raw_files(config=config)
        tsf = _tsf.read(path=path)
        if "horizon" not in tsf.attributes:
            raise ValueError(f"{path.name} has no per-series horizon attribute")
        steps = [int(row["horizon"]) for row in tsf.rows]
        unknown = sorted(set(steps) - {value for value, _ in cls.VARIANTS.values()})
        if unknown:
            raise ValueError(f"{path.name} has unexpected horizons {unknown}")
        chosen = [index for index, value in enumerate(steps) if value == test_steps]
        tsf = _tsf.TSF(
            attributes=tsf.attributes,
            header=tsf.header,
            rows=[tsf.rows[index] for index in chosen],
            series=[tsf.series[index] for index in chosen],
        )
        clients = _tsf.clients(
            tsf=tsf, test_steps=[test_steps] * len(chosen), name="CIF2016"
        )
        if len(clients) != series_count:
            raise ValueError(
                f"CIF2016 {config.variant} has {len(clients)} series; "
                f"expected {series_count}"
            )
        return cls(
            name=f"CIF2016{config.variant}",
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "frequency": "Monthly",
                "seasonality": SEASONALITY,
                "forecast_horizon": test_steps,
                "raw_files": [str(path)],
                "series": len(clients),
            },
        )
