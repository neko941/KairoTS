"""Shared EDF and EDF+ reading for the neuro data sources.

EDF stores a text header, then fixed-length data records of int16 samples.
Each signal declares its own samples per record, so one file can mix rates.
`read_edf` returns the named signals at their shared rate, in physical units.
`read_annotations` returns the EDF+ annotation channel as timed text spans.
CHB-MIT and Siena keep their own reader until the readers category lands.
"""

from pathlib import Path

import numpy as np


def _header(*, raw: bytes) -> tuple[int, float, list[str], list[int]]:
    """Record count, record seconds, signal labels and samples per record."""
    if len(raw) < 256:
        raise ValueError("EDF file is shorter than its 256-byte header")
    records = int(raw[236:244])
    duration = float(raw[244:252])
    count = int(raw[252:256])
    if len(raw) < 256 * (count + 1):
        raise ValueError("EDF file is shorter than its signal header")

    def field(*, offset: int, width: int) -> list[str]:
        start = 256 + offset * count
        return [
            raw[start + index * width : start + (index + 1) * width]
            .decode(errors="replace")
            .strip()
            for index in range(count)
        ]

    labels = field(offset=0, width=16)
    samples = [int(value) for value in field(offset=216, width=8)]
    return records, duration, labels, samples


def _scaling(*, raw: bytes, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-signal (gain, offset) from digital to physical values."""

    def field(*, offset: int, width: int) -> np.ndarray:
        start = 256 + offset * count
        return np.array(
            [
                raw[start + index * width : start + (index + 1) * width]
                .decode(errors="replace")
                .strip()
                for index in range(count)
            ],
            dtype=float,
        )

    physical_min = field(offset=104, width=8)
    physical_max = field(offset=112, width=8)
    digital_min = field(offset=120, width=8)
    digital_max = field(offset=128, width=8)
    gain = (physical_max - physical_min) / (digital_max - digital_min)
    return gain, physical_min - digital_min * gain


def edf_labels(*, path: Path) -> list[str]:
    """Signal labels of an EDF file, from its header alone."""
    with path.open("rb") as handle:
        head = handle.read(256)
        count = int(head[252:256])
        labels = handle.read(16 * count)
    return [
        labels[index * 16 : (index + 1) * 16].decode(errors="replace").strip()
        for index in range(count)
    ]


def read_edf(*, path: Path, channels: tuple[str, ...]) -> tuple[np.ndarray, float]:
    """`(steps, channels)` physical values and the sampling rate in Hz.

    Every named channel must be present and share one samples-per-record.
    A repeated label keeps its first signal.
    """
    raw = path.read_bytes()
    records, duration, labels, samples = _header(raw=raw)
    if duration <= 0:
        raise ValueError(f"{path.name}: EDF record duration is not positive")
    missing = [channel for channel in channels if channel not in labels]
    if missing:
        raise ValueError(f"{path.name}: missing EDF channels {missing}")
    columns = [labels.index(channel) for channel in channels]
    rates = {samples[column] for column in columns}
    if len(rates) != 1:
        raise ValueError(f"{path.name}: channels {channels} mix sampling rates")
    per_record = rates.pop()
    count = len(labels)
    total = sum(samples)
    data = np.frombuffer(raw, dtype="<i2", offset=256 * (count + 1))
    if len(data) < records * total:
        raise ValueError(f"{path.name}: EDF data records are truncated")
    data = data[: records * total].reshape(records, total)
    offsets = np.cumsum([0, *samples])
    picked = np.stack(
        [data[:, offsets[column] : offsets[column] + per_record] for column in columns],
        axis=2,
    ).reshape(-1, len(columns))
    gain, offset = _scaling(raw=raw, count=count)
    values = picked * gain[columns] + offset[columns]
    return values.astype(np.float32), per_record / duration


def read_annotations(*, path: Path) -> list[tuple[float, float, str]]:
    """EDF+ annotations as `(onset_seconds, duration_seconds, text)` spans.

    The timestamp-only first annotation of each record carries no text.
    It is dropped, as is any span without a duration.
    """
    raw = path.read_bytes()
    records, _, labels, samples = _header(raw=raw)
    if "EDF Annotations" not in labels:
        raise ValueError(f"{path.name}: no EDF Annotations signal")
    column = labels.index("EDF Annotations")
    count = len(labels)
    total = sum(samples)
    data = np.frombuffer(raw, dtype="<i2", offset=256 * (count + 1))
    data = data[: records * total].reshape(records, total)
    start = int(np.cumsum([0, *samples])[column])
    width = samples[column]
    body = data[:, start : start + width].astype("<i2").tobytes()
    spans: list[tuple[float, float, str]] = []
    for tal in body.split(b"\x00"):
        parts = tal.split(b"\x14")
        if len(parts) < 2 or not parts[0]:
            continue
        timing = parts[0].decode(errors="replace").split("\x15")
        text = b"\x14".join(parts[1:]).decode(errors="replace").strip(" \x14")
        if not text or len(timing) < 2:
            continue
        spans.append((float(timing[0]), float(timing[1]), text))
    return spans
