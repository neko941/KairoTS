from dataclasses import asdict

import numpy as np
import pytest
import torch

from kairots.layers.SmoothedRecurrent import run_job as _run_job
from kairots.models.ESRNNBatched import ESRNNBatched
from tests.unit.models.test_ESRNN import _config, _items


def _variant(**fields: object) -> ESRNNBatched.Config:
    settings = {
        key: value
        for key, value in asdict(_config()).items()
        if key not in ("name", "series_batch")
    }
    settings.update(fields)
    return ESRNNBatched.Config(**settings)  # type: ignore[arg-type]


@pytest.mark.parametrize("ensemble", ["simple", "specialists"])
def test_variant_with_the_codes_update_forecasts_as_esrnn(*, ensemble: str) -> None:
    # Only training differs: with one series per summed update on the CPU, the
    # variant is the faithful port.
    items = _items(count=6)
    faithful, faithful_loss = _run_job((_config(ensemble=ensemble), items, 0))
    variant, variant_loss = _run_job(
        (
            _variant(
                ensemble=ensemble,
                series_batch=1,
                batch_loss="sum",
                training_device="cpu",
            ),
            items,
            0,
        )
    )
    assert np.array_equal(faithful, variant) and faithful_loss == variant_loss


def test_variant_defaults_batch_and_average_the_series_losses() -> None:
    config = _variant(training_device="cpu")
    assert (config.series_batch, config.batch_loss, config.workers) == (256, "mean", 1)
    items = _items(count=6)
    first, loss = _run_job((config, items, 0))
    second, _ = _run_job((config, items, 0))
    assert first.shape == (6, 8) and np.isfinite(first).all() and np.isfinite(loss)
    assert np.array_equal(first, second)
    with pytest.raises(ValueError, match="workers"):
        _variant(workers=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_variant_trains_on_the_gpu() -> None:
    forecast, loss = _run_job((_variant(training_device="cuda"), _items(count=6), 0))
    assert forecast.shape == (6, 8) and np.isfinite(forecast).all()
    assert np.isfinite(loss)


def test_variant_declares_esrnns_fields_with_its_own_defaults() -> None:
    from dataclasses import fields

    from kairots.models.ESRNN import ESRNN

    faithful = {item.name: item for item in fields(ESRNN.Config)}
    variant = {item.name: item for item in fields(ESRNNBatched.Config)}
    assert set(variant) - set(faithful) == {"batch_loss", "training_device"}
    assert set(faithful) <= set(variant)
    changed = {
        name
        for name in faithful
        if faithful[name].default != variant[name].default
        or faithful[name].type != variant[name].type
    }
    assert changed == {"name", "series_batch", "workers"}
