"""Load the forecasting competition series and their official splits.

Title: The M4 Competition: 100,000 time series and 61 forecasting methods
Authors: Makridakis et al.
Venue: International Journal of Forecasting, 2020
DOI: 10.1016/j.ijforecast.2019.04.014
Preprint: none
Code: https://github.com/Mcompetitions/M4-methods/tree/6c1067e5a57161249b17289a565178dc7a3fb3ca
ID: 2303
Family: Data > Source
Tasks: Forecasting
Granularity: Yearly → Hourly
Variates: 1
Clients: 100,000 series
Samples: 253±593 (SoftwareX 2026)
CV: 0.35±0.25 (SoftwareX 2026)
Download: Auto
Data note: Six frequencies; horizons 6 to 48.

`categories` adds six one-hot channels for each series' domain in `M4-info.csv` (`CATEGORIES`, in that order).
They are constant over a series; ESRNN appends them to every input, as the winning submission did.
List them in `input_channels` after `value` to read them.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.Collection import Collection

SOURCE_REVISION = "6c1067e5a57161249b17289a565178dc7a3fb3ca"
URL_ROOT = (
    "https://raw.githubusercontent.com/Mcompetitions/M4-methods/"
    f"{SOURCE_REVISION}/Dataset"
)
INFO_SHA256 = "26a75cc9b9f65e351b39b0bdbb7e3464ac837df0baf541ab55abdd2ba1a14c88"
# Domains of M4-info.csv, in the order of the one-hot channels.
CATEGORIES = ("Demographic", "Finance", "Industry", "Macro", "Micro", "Other")


@dataclass(kw_only=True)
class M4(Collection):
    GROUP = "Competitions"
    VARIANTS: ClassVar[dict[str, tuple[str, dict[str, str], int, int, int]]] = {
        "Yearly": (
            "Yearly",
            {
                "train": (
                    "6aa668d4f04654c0bf5f07b266a51c556f0df2faf4709f852653755396a249e4"
                ),
                "test": (
                    "6dc2dd45b3af320389e2d3735cb4b3cdf320b63cbcda15d1a17193ab99702306"
                ),
            },
            23000,
            6,
            1,
        ),
        "Quarterly": (
            "Quarterly",
            {
                "train": (
                    "4450678cd493aa965c14bde984a5b62a66d8c3b2f7af1e53779bc91ff008ccdc"
                ),
                "test": (
                    "bf1cab3b969a744c220cdc148e3829803eaa5da2754270fc4f376e775cd7d0ae"
                ),
            },
            24000,
            8,
            4,
        ),
        "Monthly": (
            "Monthly",
            {
                "train": (
                    "63aaa56198b4a22279a2fec541f56921f3bed6d8e0f84e550206df9276f2e9b9"
                ),
                "test": (
                    "5e3538bf23b4a09f4078180c3e2b34859f0382e1c4f22564affc1797e8f3f48f"
                ),
            },
            48000,
            18,
            12,
        ),
        "Weekly": (
            "Weekly",
            {
                "train": (
                    "d478d3f6ed673e6ed3c2cb0fbed5425f72eedd51318ebebeb0b5ecfcefc37714"
                ),
                "test": (
                    "3b2bc4be8e636e802260dcd843ca3c5da40536a1fbe1ecb3229a97dae4f44688"
                ),
            },
            359,
            13,
            1,
        ),
        "Daily": (
            "Daily",
            {
                "train": (
                    "78e94591c60c06309f1e544fd7b2ccba28f3616b01913dd336a1d1d98483a1ec"
                ),
                "test": (
                    "633b0815626ae266d36872c4d53e95eb93ee8d43e79587fceec519eba3e6b05e"
                ),
            },
            4227,
            14,
            1,
        ),
        "Hourly": (
            "Hourly",
            {
                "train": (
                    "ea59b7783573c49077a835ab6465c7d66f1474783360f310988a9a737fbca62f"
                ),
                "test": (
                    "71a57fccb15e534d973626ada4fb87febf789e9317715b7cc6dd3b5f90db6f42"
                ),
            },
            414,
            48,
            24,
        ),
    }

    @dataclass(kw_only=True)
    class Config(Collection.Config):
        name: str = "M4"
        variant: str = "Yearly"
        seasonality: int = 1
        raw_path: str = "datasets/M4/raw"
        # Add one-hot domain channels named after CATEGORIES.
        categories: bool = False

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown M4 variant {config.variant!r}")
        period = cls.VARIANTS[config.variant][0]
        return [
            Path(config.raw_path) / fold / f"{period}-{fold.lower()}.csv"
            for fold in ("Train", "Test")
        ] + [Path(config.raw_path) / "M4-info.csv"]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown M4 variant {config.variant!r}")
        period, hashes, _, _, _ = cls.VARIANTS[config.variant]
        return tuple(
            RemoteFile(
                path=f"{fold}/{period}-{fold.lower()}.csv",
                urls=(f"{URL_ROOT}/{fold}/{period}-{fold.lower()}.csv",),
                sha256=hashes[fold.lower()],
            )
            for fold in ("Train", "Test")
        ) + (
            RemoteFile(
                path="M4-info.csv",
                urls=(f"{URL_ROOT}/M4-info.csv",),
                sha256=INFO_SHA256,
            ),
        )

    @classmethod
    def load(cls, *, config: Config) -> M4:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown M4 variant {config.variant!r}")
        period, _, series_count, test_steps, seasonality = cls.VARIANTS[config.variant]
        train_path, test_path, info_path = cls.raw_files(config=config)
        with info_path.open(newline="", encoding="utf-8") as info_file:
            metadata_rows = [
                row for row in csv.DictReader(info_file) if row["SP"] == period
            ]
        metadata = {row["M4id"]: row for row in metadata_rows}
        if len(metadata) != len(metadata_rows):
            raise ValueError(f"M4 {period} metadata has duplicate series IDs")
        if len(metadata_rows) != series_count:
            raise ValueError(
                f"M4 {period} metadata has {len(metadata_rows)} series; "
                f"expected {series_count}"
            )
        if any(
            int(row["Horizon"]) != test_steps or int(row["Frequency"]) != seasonality
            for row in metadata.values()
        ):
            raise ValueError(f"M4 {period} metadata has wrong horizon/frequency")

        def values(*, row: list[str], series_id: str, fold: str) -> np.ndarray:
            data = row[1:]
            while data and not data[-1].strip():
                data.pop()
            if not data or any(not item.strip() for item in data):
                raise ValueError(f"M4 {series_id} has empty {fold} observations")
            result = np.asarray([float(item) for item in data], dtype=np.float32)
            if not np.isfinite(result).all():
                raise ValueError(f"M4 {series_id} has non-finite {fold} values")
            return result

        clients: list[tuple[str, pl.DataFrame]] = []
        seen: set[str] = set()
        with train_path.open(newline="", encoding="utf-8") as train_file:
            train_rows = csv.reader(train_file)
            next(train_rows, None)
            with test_path.open(newline="", encoding="utf-8") as test_file:
                test_rows = csv.reader(test_file)
                next(test_rows, None)
                for train_row, test_row in zip(train_rows, test_rows, strict=True):
                    series_id = train_row[0]
                    if (
                        not series_id
                        or series_id in seen
                        or test_row[0] != series_id
                        or series_id not in metadata
                    ):
                        raise ValueError(
                            f"M4 series ID mismatch, duplicate or missing metadata: "
                            f"{series_id!r} != {test_row[0]!r}"
                        )
                    seen.add(series_id)
                    train_values = values(
                        row=train_row, series_id=series_id, fold="train"
                    )
                    test_values = values(row=test_row, series_id=series_id, fold="test")
                    if len(test_values) != test_steps:
                        raise ValueError(
                            f"M4 {series_id} has {len(test_values)} test values; "
                            f"expected {test_steps}"
                        )
                    series_values = np.concatenate((train_values, test_values))
                    columns = {
                        "date": np.arange(len(series_values)),
                        "fold": ["train"] * len(train_values)
                        + ["test"] * len(test_values),
                        "value": series_values,
                    }
                    if config.categories:
                        columns |= _category_columns(
                            category=metadata[series_id]["category"],
                            length=len(series_values),
                        )
                    clients.append((series_id, pl.DataFrame(columns)))
        if seen != set(metadata):
            raise ValueError(
                f"M4 {period} train rows omit metadata IDs: "
                f"{len(set(metadata) - seen)} omitted"
            )
        return cls(
            name=f"M4{config.variant}",
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "frequency": period,
                "seasonality": seasonality,
                "forecast_horizon": test_steps,
                "raw_files": [str(train_path), str(test_path), str(info_path)],
                "series": len(clients),
                "series_metadata": {
                    series_id: {
                        "category": row["category"],
                        "frequency": int(row["Frequency"]),
                        "starting_date": row["StartingDate"],
                    }
                    for series_id, row in metadata.items()
                },
            },
        )


def _category_columns(*, category: str, length: int) -> dict[str, np.ndarray]:
    """One constant one-hot column per domain."""
    if category not in CATEGORIES:
        raise ValueError(f"unknown M4 category {category!r}")
    return {
        name: np.full(length, float(name == category), dtype=np.float32)
        for name in CATEGORIES
    }
