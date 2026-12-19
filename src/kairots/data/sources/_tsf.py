"""Read Monash Time Series Forecasting Archive `.tsf` files into Collection clients.

A `.tsf` file has `@` header lines (`@attribute name type`, `@frequency`, `@horizon`, `@missing`, `@equallength`), then `@data`.
Each data line is the attribute values in header order, then the comma-separated series, separated by `:`.
`?` marks a missing value and is kept as NaN.
The archive's fixed-origin evaluation holds out each series' last forecast horizon, so those rows are the `test` fold.
The format is the Monash Time Series Forecasting Archive's (forecastingdata.org)."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl


@dataclass(kw_only=True)
class TSF:
    attributes: list[str]
    header: dict[str, str]
    rows: list[dict[str, str]]
    series: list[np.ndarray] = field(default_factory=list)


def zenodo(*, record: str, stem: str) -> str:
    """The archive's Zenodo download address for one zipped `.tsf` file."""
    return f"https://zenodo.org/api/records/{record}/files/{stem}.zip/content"


def read(*, path: Path) -> TSF:
    """Parse one `.tsf` file; values become float32 with NaN for `?`."""
    if not path.is_file():
        raise FileNotFoundError(f"tsf file does not exist: {path}")
    attributes: list[str] = []
    header: dict[str, str] = {}
    rows: list[dict[str, str]] = []
    series: list[np.ndarray] = []
    in_data = False
    with path.open(encoding="cp1252") as handle:
        for number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                if not line.startswith("@"):
                    raise ValueError(f"{path.name}:{number}: expected a header line")
                key, _, rest = line[1:].partition(" ")
                key = key.lower()
                if key == "attribute":
                    attributes.append(rest.split()[0])
                elif key == "data":
                    in_data = True
                else:
                    header[key] = rest.strip()
                continue
            parts = line.split(":")
            if len(parts) != len(attributes) + 1:
                raise ValueError(
                    f"{path.name}:{number}: {len(parts)} fields, "
                    f"expected {len(attributes) + 1}"
                )
            rows.append(dict(zip(attributes, parts[:-1], strict=True)))
            values = [
                math.nan if item.strip() == "?" else float(item)
                for item in parts[-1].split(",")
            ]
            series.append(np.asarray(values, dtype=np.float32))
    if not in_data:
        raise ValueError(f"{path.name} has no @data section")
    if not series:
        raise ValueError(f"{path.name} has no series")
    return TSF(attributes=attributes, header=header, rows=rows, series=series)


def clients(
    *, tsf: TSF, test_steps: list[int], name: str
) -> list[tuple[str, pl.DataFrame]]:
    """One client per series; its last `test_steps` rows are the test fold."""
    result: list[tuple[str, pl.DataFrame]] = []
    seen: set[str] = set()
    for row, values, steps in zip(tsf.rows, tsf.series, test_steps, strict=True):
        series_id = row.get("series_name", "")
        if not series_id or series_id in seen:
            raise ValueError(f"{name} has an empty or duplicate series {series_id!r}")
        seen.add(series_id)
        if not 0 < steps < len(values):
            raise ValueError(
                f"{name} {series_id}: {steps} test steps for {len(values)} values"
            )
        if np.isinf(values).any():
            raise ValueError(f"{name} {series_id} has an infinite value")
        result.append(
            (
                series_id,
                pl.DataFrame(
                    {
                        "date": np.arange(len(values)),
                        "fold": ["train"] * (len(values) - steps) + ["test"] * steps,
                        "value": values,
                    }
                ),
            )
        )
    return result
