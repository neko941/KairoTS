"""Shared loading for the Trondheim HAR accelerometry benchmarks.

HAR70+ and HARTH share one layout: one CSV per subject.
Its columns are a timestamp, two three-axis accelerometers (lower back and right thigh, in g) and a per-step activity code.
Recordings are cut into fixed windows.
A window whose steps do not all carry one activity code is dropped, so every sample has one unambiguous label.
One client per subject; its samples are in recording order.
"""

from pathlib import Path

import numpy as np
import polars as pl

CHANNELS = (
    "back_x",
    "back_y",
    "back_z",
    "thigh_x",
    "thigh_y",
    "thigh_z",
)
SAMPLING_HZ = 50


def check_subjects(
    *,
    name: str,
    subjects: tuple[str, ...],
    selected: tuple[str, ...],
    test_subjects: tuple[str, ...],
    validation_subjects: tuple[str, ...],
) -> tuple[str, ...]:
    """Validate subject selection; return the subjects to load, in archive order."""
    chosen = selected or subjects
    unknown = (set(chosen) | set(test_subjects) | set(validation_subjects)) - set(
        subjects
    )
    if unknown:
        raise ValueError(f"unknown {name} subjects {sorted(unknown)}")
    if set(test_subjects) & set(validation_subjects):
        raise ValueError(f"{name} test_subjects and validation_subjects overlap")
    if not set(test_subjects) <= set(chosen) or not set(validation_subjects) <= set(
        chosen
    ):
        raise ValueError(f"{name} fold subjects must be among the loaded subjects")
    return tuple(subject for subject in subjects if subject in chosen)


def window_steps(*, name: str, window_seconds: float, stride_seconds: float) -> int:
    """Window length in steps at the shared 50 Hz rate."""
    if window_seconds <= 0 or stride_seconds < 0:
        raise ValueError(f"{name} needs window_seconds > 0, stride_seconds >= 0")
    return int(window_seconds * SAMPLING_HZ + 0.5)


def load_subjects(
    *,
    name: str,
    paths: list[Path],
    subjects: tuple[str, ...],
    classes: dict[int, str],
    test_subjects: tuple[str, ...],
    validation_subjects: tuple[str, ...],
    window_seconds: float,
    stride_seconds: float,
    downsample: dict[str, int] | None = None,
) -> tuple[list[tuple[str, pl.DataFrame]], dict[str, object]]:
    """Cut each subject CSV into pure-label windows; one client per subject.

    `downsample` maps a subject to an integer factor for recordings stored above 50 Hz.
    Channels are averaged over each group of that many steps, and the label is the group's first step's, restoring the shared rate before windowing.
    """
    length = window_steps(
        name=name, window_seconds=window_seconds, stride_seconds=stride_seconds
    )
    stride = int(stride_seconds * SAMPLING_HZ + 0.5) or length
    class_ids = {code: index for index, code in enumerate(classes)}
    clients: list[tuple[str, pl.DataFrame]] = []
    rows: dict[str, int] = {}
    windows: dict[str, int] = {}
    sample_id = 0
    for subject, path in zip(subjects, paths, strict=True):
        if not path.is_file():
            raise FileNotFoundError(f"{name} raw file does not exist: {path}")
        frame = pl.read_csv(path)
        missing = {"timestamp", "label", *CHANNELS} - set(frame.columns)
        if missing:
            raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
        values = frame.select(CHANNELS).to_numpy().astype(np.float64)
        codes = frame.get_column("label").to_numpy()
        factor = (downsample or {}).get(subject, 1)
        if factor > 1:
            usable = len(values) // factor * factor
            values = values[:usable].reshape(-1, factor, len(CHANNELS)).mean(axis=1)
            codes = codes[:usable:factor]
        rows[subject] = len(values)
        unknown = sorted(set(codes.tolist()) - set(classes))
        if unknown:
            raise ValueError(f"{path.name}: unknown activity codes {unknown}")
        starts = np.arange(0, len(values) - length + 1, stride)
        pure = [
            start
            for start in starts
            if np.all(codes[start : start + length] == codes[start])
        ]
        windows[subject] = len(pure)
        fold = (
            "test"
            if subject in test_subjects
            else "validation"
            if subject in validation_subjects
            else "train"
        )
        if pure:
            stacked = np.stack([values[start : start + length] for start in pure])
            labels = np.array([class_ids[int(codes[start])] for start in pure])
            count = len(pure)
            client = pl.DataFrame(
                {
                    "sample": np.repeat(
                        np.arange(sample_id, sample_id + count, dtype=np.int32), length
                    ),
                    "step": np.tile(np.arange(length, dtype=np.int32), count),
                    "fold": [fold] * (count * length),
                    "label": np.repeat(labels.astype(np.int32), length),
                    **dict(
                        zip(CHANNELS, stacked.reshape(-1, len(CHANNELS)).T, strict=True)
                    ),
                }
            )
            sample_id += count
        else:
            client = pl.DataFrame(
                schema={
                    "sample": pl.Int32,
                    "step": pl.Int32,
                    "fold": pl.String,
                    "label": pl.Int32,
                    **dict.fromkeys(CHANNELS, pl.Float64),
                }
            )
        clients.append((subject, client))
    manifest: dict[str, object] = {
        "raw_files": [str(path) for path in paths],
        "classes": list(classes.values()),
        "label_codes": list(classes),
        "subjects": list(subjects),
        "test_subjects": list(test_subjects),
        "validation_subjects": list(validation_subjects),
        "sampling_hz": SAMPLING_HZ,
        "rows_per_subject": rows,
        "windows_per_subject": windows,
    }
    return clients, manifest
