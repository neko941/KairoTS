"""Shared schema and CSV reader for the ETT benchmark family.

Granularity: 1 hour (ETTh) · 15 min (ETTm)
Variates: 7
Clients: 2 (default: ETTh1 + ETTh2)
Samples: 14,400±0 (SoftwareX 2026)
CV: 0.74±0.29 (SoftwareX 2026)
Download: Auto
Data note: Variants ETTh1, ETTh2, ETTm1, ETTm2.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.Composite import Composite
from kairots.data.kinds.Multivariate import Multivariate


@dataclass(kw_only=True)
class ETDataset(Multivariate):
    GROUP = "Energy"
    VARIANTS: ClassVar[dict[str, tuple[str, str]]] = {
        "ETTh1": (
            "hourly",
            "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
        ),
        "ETTh2": (
            "hourly",
            "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
        ),
        "ETTm1": (
            "15min",
            "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
        ),
        "ETTm2": (
            "15min",
            "db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd",
        ),
        "hourly": ("hourly", ""),
    }
    URL_ROOT = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small"

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "ETDataset"
        raw_path: str = "datasets/ETDataset/raw"
        variant: str = "hourly"
        input_channels: tuple[str, ...] = (
            "HUFL",
            "HULL",
            "MUFL",
            "MULL",
            "LUFL",
            "LULL",
            "OT",
        )

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        """Raw files this source reads, known without reading them."""
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown ETDataset variant {config.variant!r}")
        if config.variant == "hourly":
            return [
                path
                for variant in ("ETTh1", "ETTh2")
                for path in cls.raw_files(
                    config=cls.Config(raw_path=config.raw_path, variant=variant)
                )
            ]
        return [Path(config.raw_path) / config.variant / f"{config.variant}.csv"]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        """The variant's CSV from the official ETDataset repository."""
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown ETDataset variant {config.variant!r}")
        if config.variant == "hourly":
            return tuple(
                remote
                for variant in ("ETTh1", "ETTh2")
                for remote in cls.remote_files(config=cls.Config(variant=variant))
            )
        _, sha256 = cls.VARIANTS[config.variant]
        return (
            RemoteFile(
                path=f"{config.variant}/{config.variant}.csv",
                urls=(f"{cls.URL_ROOT}/{config.variant}.csv",),
                sha256=sha256,
            ),
        )

    @classmethod
    def load(cls, *, config: Config) -> ETDataset | Composite:
        if config.variant == "hourly":
            members = [
                cls.load(
                    config=cls.Config(
                        raw_path=config.raw_path,
                        input_channels=config.input_channels,
                        variant=variant,
                    )
                )
                for variant in ("ETTh1", "ETTh2")
            ]
            return _ETDatasetHour(
                name="ETDatasetHour",
                input_channels=config.input_channels,
                timestamps={
                    key: value
                    for member in members
                    for key, value in member.timestamps.items()
                },
                clients=[
                    (name, frame) for _, name, frame in Composite.join(members=members)
                ],
                manifest_fields={
                    "raw_files": [
                        path
                        for member in members
                        for path in member.manifest_fields["raw_files"]
                    ],
                    "members": [member.name for member in members],
                    "frequency": "hourly",
                },
            )
        (path,) = cls.raw_files(config=config)
        if not path.is_file():
            raise FileNotFoundError(f"ETT raw file does not exist: {path}")
        frame = pl.read_csv(path, try_parse_dates=True)
        required = {"date", *config.input_channels}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
        frequency, _ = cls.VARIANTS[config.variant]
        return cls(
            name=config.variant,
            input_channels=config.input_channels,
            timestamps={path.stem: tuple(frame.get_column("date").to_list())},
            clients=[(path.stem, frame.select(["date", *config.input_channels]))],
            manifest_fields={"raw_files": [str(path)], "frequency": frequency},
        )


@dataclass(kw_only=True)
class _ETDatasetHour(Composite):
    pass
