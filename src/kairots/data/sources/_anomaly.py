"""Shared loading for the TSLib anomaly-detection benchmarks (MSL, SMAP, PSM, SWaT).

Each benchmark has a train part (unlabeled, mostly normal), a test part and per-step test labels.
One client holds train then test rows with an integer `date`, a `fold` and a `label` (0 on train).

TSLib joins the telemetry entities of MSL and SMAP end to end; `entities` cuts them apart again.
The entity lengths are those of the original files, and the labels rebuilt from `labeled_anomalies.csv` match TSLib's at every step."""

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


def scaled(*, values: np.ndarray) -> np.ndarray:
    """Min-max scaling of one file by its own range; a constant channel becomes 0."""
    low, high = np.nanmin(values, axis=0), np.nanmax(values, axis=0)
    span = high - low
    return (values - low) / np.where(span < 10 * np.finfo(span.dtype).eps, 1, span)


def entities(
    *,
    lengths: tuple[tuple[str, int, int], ...],
    train: np.ndarray,
    test: np.ndarray,
    labels: np.ndarray,
    channels: tuple[str, ...],
    selected: tuple[str, ...],
    scale_files: bool,
) -> list[tuple[str, pl.DataFrame]]:
    """One client per (entity, train steps, test steps) of the joined arrays."""
    if len(train) != sum(steps for _, steps, _ in lengths) or len(test) != sum(
        steps for _, _, steps in lengths
    ):
        raise ValueError("entity lengths and joined arrays differ")
    clients = []
    first_train = first_test = 0
    for name, train_steps, test_steps in lengths:
        last_train, last_test = first_train + train_steps, first_test + test_steps
        clients.append(
            (
                name,
                frame(
                    train=train[first_train:last_train],
                    test=test[first_test:last_test],
                    labels=labels[first_test:last_test],
                    channels=channels,
                    selected=selected,
                    scale_files=scale_files,
                ),
            )
        )
        first_train, first_test = last_train, last_test
    return clients


def frame(
    *,
    train: np.ndarray,
    test: np.ndarray,
    labels: np.ndarray,
    channels: tuple[str, ...],
    selected: tuple[str, ...],
    scale_files: bool = False,
) -> pl.DataFrame:
    """One client: the `selected` channels of train then test, with fold and label."""
    if train.shape[1] != len(channels) or test.shape[1] != len(channels):
        raise ValueError(f"expected {len(channels)} channels")
    if len(labels) != len(test):
        raise ValueError("test labels and test rows differ in length")
    unknown = set(selected) - set(channels)
    if unknown:
        raise ValueError(f"unknown channels: {sorted(unknown)}")
    if scale_files:
        train, test = scaled(values=train), scaled(values=test)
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
