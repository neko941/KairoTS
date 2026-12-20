"""Forecasts fitted per series during training and looked up at evaluation, for transductive methods (ESRNN, ETS).

Such a method fits each series from its whole history.
The configs therefore keep one train window per series, the one that ends at the train cut (`TestFold.last_train_window`).
Its input and target together are the train series; the test window's input, padded on the left (`TestFold.pad_input`), is the same series.
A series is recognized by the SHA-1 of its kept float32 values, so a forecast reaches its series however batches are shuffled or pooled."""

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

KEY_BYTES = 20


@dataclass(kw_only=True)
class Series:
    key: bytes
    values: NDArray[np.float32]
    covariates: NDArray[np.float32]


def series_key(*, values: NDArray[np.float32]) -> bytes:
    return hashlib.sha1(values.astype(np.float32).tobytes()).digest()


def window_series(*, batch_x: Tensor, batch_y: Tensor, keep: int) -> Series:
    """The train series behind one window `[length, channels]`: channel 0 of input and target, its last `keep` finite points.

    Channels after the first are read at the input's last observed step, as constant covariates.
    A task that lays out covariates (`Forecasting.target_channels`) appends NaN horizon rows to the input, which are skipped."""
    history = torch.cat((batch_x[:, 0], batch_y[:, 0])).detach().cpu().to(torch.float32)
    values = history[torch.isfinite(history)].numpy()[-keep:]
    observed = torch.isfinite(batch_x[:, 0]).nonzero().flatten()
    last = int(observed[-1]) if len(observed) else batch_x.shape[0] - 1
    covariates = batch_x[last, 1:].detach().cpu().to(torch.float32).numpy()
    return Series(key=series_key(values=values), values=values, covariates=covariates)


def collect(*, batches: list[tuple[Tensor, Tensor]], keep: int) -> list[Series]:
    """Distinct series behind the windows of every batch, in first-seen order."""
    found: dict[bytes, Series] = {}
    for batch_x, batch_y in batches:
        for row in range(batch_x.shape[0]):
            item = window_series(batch_x=batch_x[row], batch_y=batch_y[row], keep=keep)
            found.setdefault(item.key, item)
    return list(found.values())


def pack_keys(*, items: list[Series]) -> Tensor:
    joined = b"".join(item.key for item in items)
    return torch.tensor(
        np.frombuffer(joined, dtype=np.uint8).reshape(len(items), KEY_BYTES).copy()
    )


def lookup(
    *,
    keys: Tensor,
    forecasts: Tensor,
    batch_x: Tensor,
    name: str,
    cache: dict[str, Any] | None = None,
) -> Tensor:
    """Stored forecasts `[batch, output_length, 1]` of the series whose input is each row of `batch_x`.

    Before fitting, as in a shape check, the forecasts are zeros.
    `cache`, a dict the model keeps, holds the key index between calls while `keys` is the same tensor.
    Without it every call indexes every key again, which dominates evaluation over many series."""
    if keys.shape[0] == 0:
        return torch.zeros(
            batch_x.shape[0],
            forecasts.shape[1],
            1,
            device=batch_x.device,
            dtype=batch_x.dtype,
        )
    if cache is not None and cache.get("keys") is keys:
        index = cache["index"]
    else:
        stored_keys = keys.detach().cpu().numpy()
        index = {key.tobytes(): row for row, key in enumerate(stored_keys)}
        if cache is not None:
            cache.update(keys=keys, index=index)
    histories = batch_x[:, :, 0].detach().cpu().to(torch.float32)
    rows = []
    for values in histories:
        key = series_key(values=values[torch.isfinite(values)].numpy())
        if key not in index:
            raise KeyError(f"{name} was not fitted on this series")
        rows.append(index[key])
    stored = forecasts[rows].to(device=batch_x.device, dtype=batch_x.dtype)
    return stored.unsqueeze(-1)


def carry_index(*, cache: dict[str, Any], before: Tensor, after: Tensor) -> None:
    """Keep a lookup cache's key index when a state load brings back the same keys.

    An evaluation that loads each client's parameters reloads the keys as a new tensor every time.
    Equal keys keep their index instead of indexing every series again per client."""
    if (
        cache.get("keys") is before
        and before.shape == after.shape
        and torch.equal(before.to(after.device), after)
    ):
        cache["keys"] = after
