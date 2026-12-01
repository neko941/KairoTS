"""Shared loading for the TSLib anomaly-detection benchmarks (MSL, SMAP, PSM, SWaT).

Each benchmark has a train part (unlabeled, mostly normal), a test part and per-step test labels.
One client holds train then test rows with an integer `date`, a `fold` and a `label` (0 on train)."""

from pathlib import Path

import numpy as np
import polars as pl

from kairots.data._download import RemoteFile

URL_ROOT = "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main"


def remote(
    *, directory: str, files: dict[str, str], original: str = ""
) -> tuple[RemoteFile, ...]:
    """The `original` host first when given, then TSLib's copies on Hugging Face, pinned by SHA-256."""
    return tuple(
        RemoteFile(
            path=name,
            urls=(
                *((f"{original}/{name}",) if original else ()),
                f"{URL_ROOT}/{directory}/{name}",
            ),
            sha256=digest,
        )
        for name, digest in files.items()
    )


def raw(*, raw_path: str, files: dict[str, str]) -> list[Path]:
    return [Path(raw_path) / name for name in files]


def frame(
    *,
    train: np.ndarray,
    test: np.ndarray,
    labels: np.ndarray,
    channels: tuple[str, ...],
    selected: tuple[str, ...],
) -> pl.DataFrame:
    """One client: the `selected` channels of train then test, with fold and label."""
    if train.shape[1] != len(channels) or test.shape[1] != len(channels):
        raise ValueError(f"expected {len(channels)} channels")
    if len(labels) != len(test):
        raise ValueError("test labels and test rows differ in length")
    unknown = set(selected) - set(channels)
    if unknown:
        raise ValueError(f"unknown channels: {sorted(unknown)}")
    columns = [channels.index(name) for name in selected]
    # TSLib and the FITS code replace missing values with 0 (PSM has some).
    values = np.nan_to_num(np.concatenate([train, test])[:, columns]).astype(np.float32)
    return pl.DataFrame(
        {
            "date": np.arange(len(values)),
            "fold": ["train"] * len(train) + ["test"] * len(test),
            "label": np.concatenate([np.zeros(len(train)), labels]).astype(np.int32),
            **dict(zip(selected, values.T, strict=True)),
        }
    )
