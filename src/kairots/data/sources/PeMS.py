"""PeMS traffic sensor network datasets."""

from csv import DictReader
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import ClassVar

import numpy as np
import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.SpatioTemporal import SpatioTemporal

URL_ROOT = "https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/refs/heads/main/data"


@dataclass(kw_only=True)
class PeMS(SpatioTemporal):
    TASKS = ("Forecasting",)
    VARIANTS: ClassVar[dict[str, tuple[datetime, dict[str, str]]]] = {
        "PEMS08": (
            datetime(2016, 7, 1),
            {
                "npz": (
                    "e1d03ce74e9fb79149e6e7c37c680214"
                    + "822c4a285baa2f42278cacabcd25c075"
                ),
                "csv": (
                    "859d68e7583ed4e6016588eaaca494d3"
                    + "ece286dae361614c5c1833017f87eaa7"
                ),
            },
        )
    }

    @dataclass(kw_only=True)
    class Config(SpatioTemporal.Config):
        name: str = "PeMS"
        variant: str = "PEMS08"
        raw_path: str = "datasets/PeMS/raw"
        input_channels: tuple[str, ...] = ("flow", "occupancy", "speed")

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown PeMS district {config.variant!r}")
        return [
            Path(config.raw_path) / config.variant / f"{config.variant}.{suffix}"
            for suffix in ("npz", "csv")
        ]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown PeMS district {config.variant!r}")
        hashes = cls.VARIANTS[config.variant][1]
        return tuple(
            RemoteFile(
                path=f"{config.variant}/{config.variant}.{suffix}",
                urls=(f"{URL_ROOT}/{config.variant}/{config.variant}.{suffix}",),
                sha256=hashes[suffix],
            )
            for suffix in ("npz", "csv")
        )

    @classmethod
    def load(cls, *, config: Config) -> PeMS:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown PeMS district {config.variant!r}")
        start = cls.VARIANTS[config.variant][0]
        npz_path, csv_path = cls.raw_files(config=config)
        with np.load(npz_path) as archive:
            values = archive["data"]
        if values.ndim != 3 or values.shape[-1] != len(config.input_channels):
            raise ValueError("PeMS array feature axis does not match input_channels")
        steps, num_nodes, _ = values.shape
        network_values = values.transpose(1, 0, 2).reshape(
            -1, len(config.input_channels)
        )
        dates = np.tile(
            np.datetime64(start, "us") + np.arange(steps) * np.timedelta64(5, "m"),
            num_nodes,
        )
        with csv_path.open(newline="", encoding="utf-8") as handle:
            graph = [
                [int(edge["from"]), int(edge["to"]), float(edge["cost"])]
                for edge in DictReader(handle)
            ]
        frame = pl.DataFrame(
            {
                "date": dates,
                "node": np.repeat(np.arange(num_nodes, dtype=np.int32), steps),
                **dict(zip(config.input_channels, network_values.T, strict=True)),
            }
        )
        return cls(
            name=config.variant,
            input_channels=config.input_channels,
            timestamps={},
            clients=[(config.variant, frame)],
            manifest_fields={
                "raw_files": [str(path) for path in (npz_path, csv_path)],
                "num_nodes": num_nodes,
                "graph": graph,
            },
        )
