"""Load traffic detector measurements grouped by district.

Title: Spatial-Temporal Synchronous Graph Convolutional Networks: A New Framework for Spatial-Temporal Network Data Forecasting
Authors: Song et al.
Venue: AAAI Conference on Artificial Intelligence, 2020
DOI: 10.1609/aaai.v34i01.5438
Preprint: none
Code: none
ID: 5266
Family: Data > Source
Tasks: Forecasting
Granularity: 5 min
Variates: 1 or 3
Clients: 170 sensors (PEMS08) (SoftwareX 2026)
Samples: 17,856±0 (PEMS08) (SoftwareX 2026)
Download: Auto
Data note: Districts PEMS03, 04, 07, 08; 04 and 08 have flow, occupancy and speed.

The files are the ASTGNN repository's copies (Guo et al.), the PEMS03/04/07/08 sets of the STSGCN and Time-Series-Library benchmarks.
PEMS04 and PEMS08 have flow, occupancy and speed; PEMS03 and PEMS07 have flow only.
Dates count five-minute steps from each district's first day; the arrays carry no timestamps.
PEMS07 has 98 days, so its dates end on 2017-08-06, short of the 2017-08-31 its benchmark papers list.
PEMS03's graph names sensors by station id, mapped to array positions by `PEMS03.txt`.
"""

from csv import DictReader
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import ClassVar

import numpy as np
import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.SpatioTemporal import SpatioTemporal

REVISION = "9c2e19b98c4cedf1f35214d8789685b6381b3aad"
URL_ROOT = f"https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/{REVISION}/data"
FLOW = ("flow",)
THREE = ("flow", "occupancy", "speed")


@dataclass(frozen=True)
class Variant:
    start: datetime
    nodes: int
    channels: tuple[str, ...]
    # sha256 per file suffix.
    files: dict[str, str]


@dataclass(kw_only=True)
class PeMS(SpatioTemporal):
    GROUP = "Traffic"
    TASKS = ("Forecasting",)
    VARIANTS: ClassVar[dict[str, Variant]] = {
        "PEMS03": Variant(
            nodes=358,
            start=datetime(2018, 9, 1),
            channels=FLOW,
            files={
                "npz": "34859517425eded66a0014db63de54b95d0428c38890741a1710ed4d3b043de8",
                "csv": "b978bc1fee8172ac0bb02e6478f0376b68d172ee88c0c3121c60241e42c89fc6",
                "txt": "553bd79618c1e7eb195b467b5a3114d44c5adb43f7ab8b19789fd9dfaa43c439",
            },
        ),
        "PEMS04": Variant(
            nodes=307,
            start=datetime(2018, 1, 1),
            channels=THREE,
            files={
                "npz": "95a3c9b720fffdb85f0330d09bfab41b0b3cad0ca86c0d7d5f3accacb4ac999a",
                "csv": "68ffaa80447eb34428a9999dc28363c61406ec0fd714686d0582d2386ac6f5f7",
            },
        ),
        "PEMS07": Variant(
            nodes=883,
            start=datetime(2017, 5, 1),
            channels=FLOW,
            files={
                "npz": "a07887e610aa986276209bc9384d14ed7858fdcad1ded67f53dca19eb828600b",
                "csv": "f7d127ebf976f1e2d93dc7d7275cef6d8c4c1828c7c8bfbaf3ee1254491314f1",
            },
        ),
        "PEMS08": Variant(
            nodes=170,
            start=datetime(2016, 7, 1),
            channels=THREE,
            files={
                "npz": "e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075",
                "csv": "859d68e7583ed4e6016588eaaca494d3ece286dae361614c5c1833017f87eaa7",
            },
        ),
    }

    @dataclass(kw_only=True)
    class Config(SpatioTemporal.Config):
        name: str = "PeMS"
        variant: str = "PEMS08"
        raw_path: str = "datasets/PeMS/raw"
        # Empty takes the district's channels.
        input_channels: tuple[str, ...] = ()

        def __post_init__(self) -> None:
            if self.variant not in PeMS.VARIANTS:
                raise ValueError(f"unknown PeMS district {self.variant!r}")
            if not self.input_channels:
                self.input_channels = PeMS.VARIANTS[self.variant].channels

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [
            Path(config.raw_path) / config.variant / f"{config.variant}.{suffix}"
            for suffix in cls.VARIANTS[config.variant].files
        ]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return tuple(
            RemoteFile(
                path=f"{config.variant}/{config.variant}.{suffix}",
                urls=(f"{URL_ROOT}/{config.variant}/{config.variant}.{suffix}",),
                sha256=sha256,
            )
            for suffix, sha256 in cls.VARIANTS[config.variant].files.items()
        )

    @classmethod
    def node_count(cls, *, config: Config) -> int:
        """The district's sensor count, known without reading its files."""
        return cls.VARIANTS[config.variant].nodes

    @classmethod
    def graph(cls, *, config: Config) -> list[list[float]]:
        """The road graph as `[from, to, cost]` edges between node positions."""
        _, csv_path, *id_path = cls.raw_files(config=config)
        position = None
        if id_path:
            stations = id_path[0].read_text(encoding="utf-8").split()
            position = {int(station): index for index, station in enumerate(stations)}
        with csv_path.open(newline="", encoding="utf-8") as handle:
            return [
                [
                    *(
                        position[int(edge[end])] if position else int(edge[end])
                        for end in ("from", "to")
                    ),
                    float(edge.get("cost") or edge["distance"]),
                ]
                for edge in DictReader(handle)
            ]

    @classmethod
    def load(cls, *, config: Config) -> PeMS:
        variant = cls.VARIANTS[config.variant]
        npz_path = cls.raw_files(config=config)[0]
        with np.load(npz_path) as archive:
            values = archive["data"]
        if values.ndim != 3 or values.shape[-1] != len(config.input_channels):
            raise ValueError("PeMS array feature axis does not match input_channels")
        steps, num_nodes, _ = values.shape
        network_values = values.transpose(1, 0, 2).reshape(
            -1, len(config.input_channels)
        )
        dates = np.tile(
            np.datetime64(variant.start, "us")
            + np.arange(steps) * np.timedelta64(5, "m"),
            num_nodes,
        )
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
                "raw_files": [str(path) for path in cls.raw_files(config=config)],
                "num_nodes": num_nodes,
                "graph": cls.graph(config=config),
            },
        )
