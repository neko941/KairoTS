"""Load mobile Internet traffic of Milan and Trentino grouped by region.

Title: A multi-source dataset of urban life in the city of Milan and the Province of Trentino
Authors: Barlacchi et al.
Venue: Scientific Data, 2015
DOI: 10.1038/sdata.2015.55
Preprint: none
Code: none
ID: 112890907
Family: Data > Source
Tasks: Forecasting
Granularity: 10 min
Variates: 1
Clients: 88 (Milano) or 223 (Trentino)
Samples: 8,928
Span: 2013-11-01 → 2014-01-01
Download: Auto

Telecom Italia published call detail records on a grid of cells.
The files here are the per-region sums that Zhang et al. publish with FedGCC (doi:10.1109/TCCN.2024.3524183).
There is one series per Milan neighbourhood or Trentino municipality.
Each client is one region with one channel, the Internet traffic volume.
`hourly` adds up the six steps of each hour.
`locations` gives each region's longitude and latitude: the centroid of its largest polygon on the published map.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.Multivariate import Multivariate

REVISION = "8757694f640d1cc560a0ace6d04f1cf3458b4553"
URL_ROOT = f"https://raw.githubusercontent.com/chuanting/FedGCC/{REVISION}/data"
# Per area: the map's region-name property, then sha256 per file, traffic first.
AREAS = {
    "Milano": (
        "NIL",
        {
            "milano_traffic_nid.csv": "737214fc600089d42cd6c6a59b9c1b146f48239b28b716143c48d6ced79cbf28",
            "milano.geojson": "141559d8730dd4d58a503fc59a796a88ceb9f8d8bca5eac8fc7db99bacb2de60",
        },
    ),
    "Trentino": (
        "NAME_3",
        {
            "trentino_traffic_nid.csv": "c47329a0ac901b78595b619a68efcb24d12793b1b9338f3e3a2c603c8c5e340b",
            "trento.geojson": "8dfae12fc87cf1940c129c5632729dad672e76a4068c8cbe0cc24220f1a7d4d3",
        },
    ),
}


@dataclass(kw_only=True)
class TelecomItalia(Multivariate):
    GROUP = "Traffic"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "TelecomItalia"
        variant: str = "Milano"
        raw_path: str = "datasets/TelecomItalia/raw"
        input_channels: tuple[str, ...] = ("internet",)
        hourly: bool = False
        # One day; 0 takes 24 steps when `hourly`, else 144.
        seasonality: int = 0

        def __post_init__(self) -> None:
            if self.variant not in AREAS:
                raise ValueError(f"TelecomItalia variant is one of {sorted(AREAS)}")
            if self.input_channels != ("internet",):
                raise ValueError("TelecomItalia has one channel, 'internet'")
            self.seasonality = self.seasonality or (24 if self.hourly else 144)

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [Path(config.raw_path) / name for name in AREAS[config.variant][1]]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return tuple(
            RemoteFile(path=name, urls=(f"{URL_ROOT}/{name}",), sha256=sha256)
            for name, sha256 in AREAS[config.variant][1].items()
        )

    @classmethod
    def _traffic(cls, *, config: Config) -> pl.DataFrame:
        frame = pl.read_csv(cls.raw_files(config=config)[0], infer_schema_length=None)
        return frame.rename({frame.columns[0]: "date"}).with_columns(
            pl.col("date").str.to_datetime("%Y-%m-%d %H:%M:%S")
        )

    @classmethod
    def locations(cls, *, config: Config) -> dict[str, tuple[float, float]]:
        """Longitude and latitude per region, in client order."""
        traffic_path, map_path = cls.raw_files(config=config)
        features = json.loads(map_path.read_text(encoding="utf-8"))["features"]
        key = AREAS[config.variant][0]
        places = {
            feature["properties"][key]: centroid(geometry=feature["geometry"])
            for feature in features
        }
        regions = pl.read_csv(traffic_path, n_rows=0).columns[1:]
        return {region: places[region] for region in regions}

    @classmethod
    def load(cls, *, config: Config) -> TelecomItalia:
        frame = cls._traffic(config=config)
        if config.hourly:
            frame = frame.group_by(
                pl.col("date").dt.truncate("1h"), maintain_order=True
            ).agg(pl.all().exclude("date").sum())
        dates: tuple[datetime, ...] = tuple(frame["date"].to_list())
        regions = frame.columns[1:]
        return cls(
            name=config.variant,
            input_channels=config.input_channels,
            timestamps=dict.fromkeys(regions, dates),
            clients=[
                (
                    region,
                    frame.select(
                        "date", pl.col(region).cast(pl.Float64).alias("internet")
                    ),
                )
                for region in regions
            ],
            manifest_fields={
                "raw_files": [str(path) for path in cls.raw_files(config=config)],
                "frequency": "1h" if config.hourly else "10min",
            },
        )


def centroid(*, geometry: dict[str, Any]) -> tuple[float, float]:
    """Area centroid of the outer ring of the largest polygon."""
    polygons = geometry["coordinates"]
    if geometry["type"] == "Polygon":
        polygons = [polygons]
    centre, largest = np.zeros(2), 0.0
    for polygon in polygons:
        ring = np.asarray(polygon[0], dtype=np.float64)[:, :2]
        # Around the first corner: cross products of raw degrees nearly cancel.
        head, tail = ring[:-1] - ring[0], ring[1:] - ring[0]
        cross = head[:, 0] * tail[:, 1] - tail[:, 0] * head[:, 1]
        area = cross.sum()
        if abs(area) > largest:
            largest = abs(area)
            centre = ring[0] + cross @ (head + tail) / (3 * area)
    return float(centre[0]), float(centre[1])
