"""Shared Panel frame building for the neuro data sources."""

import numpy as np
import polars as pl


def panel_client(
    *,
    channels: tuple[str, ...],
    windows: np.ndarray,
    labels: np.ndarray,
    fold: str | np.ndarray,
    first_sample: int,
) -> pl.DataFrame:
    """One client frame from `(samples, steps, channels)` windows."""
    count, length, _ = windows.shape
    values = windows.reshape(-1, len(channels))
    folds = pl.Series(
        [fold] * count if isinstance(fold, str) else fold, dtype=pl.String
    )
    rows = np.repeat(np.arange(count, dtype=np.uint32), length)
    return pl.DataFrame(
        {
            "sample": np.repeat(
                np.arange(first_sample, first_sample + count, dtype=np.int32),
                length,
            ),
            "step": np.tile(np.arange(length, dtype=np.int32), count),
            "fold": folds.gather(pl.Series(rows)),
            "label": np.repeat(labels.astype(np.int32), length),
            **dict(zip(channels, values.T, strict=True)),
        }
    )
