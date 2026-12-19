from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from kairots.config.schema import Experiment


def test_naive2_reseasonalizes_a_seasonal_series() -> None:
    from kairots.models.Naive2 import Naive2

    factors = [0.8, 1.2, 1.0, 1.0]
    values = torch.tensor(factors * 4, dtype=torch.float64) * 100
    model = Naive2(config=Naive2.Config(output_length=6, seasonality=4))
    forecast = model(batch_x=values[None, :, None])
    expected = [100 * factor for factor in factors + factors[:2]]
    assert forecast[0, :, 0].tolist() == pytest.approx(expected)
    assert not list(model.parameters())


def test_naive2_is_naive_when_not_seasonal_and_ignores_padding() -> None:
    from kairots.models.Naive2 import Naive2

    model = Naive2(config=Naive2.Config(output_length=3, seasonality=4))
    # Fewer than three periods: the test is skipped, so the last value repeats.
    short = torch.tensor([[math.nan, math.nan, 5.0, 7.0, 3.0]])[:, :, None]
    assert model(batch_x=short)[0, :, 0].tolist() == [3.0, 3.0, 3.0]
    with pytest.raises(ValueError, match="observed"):
        model(batch_x=torch.full((1, 4, 1), math.nan))


def test_seasonality_test_follows_the_reference_limits() -> None:
    from kairots.models.Naive2 import autocorrelation, seasonal

    steps = np.arange(48)
    wave = 10 + np.sin(2 * np.pi * steps / 12)
    assert seasonal(values=wave, period=12)
    assert not seasonal(values=np.ones(48), period=12)
    assert not seasonal(values=wave, period=1)
    # R's acf stops at floor(10 log10 n) lags: 72 hourly steps reach lag 18 only.
    hourly = 10 + np.sin(2 * np.pi * np.arange(72) / 24)
    assert not seasonal(values=hourly, period=24)
    assert autocorrelation(values=np.array([1.0, 2.0, 3.0]), lag=1) == pytest.approx(
        0.0
    )


def test_naive2_takes_its_seasonality_from_the_source() -> None:
    path = Path(__file__).parents[3] / "configs/reproduce/M4/Table4-Naive2-Hourly.json"
    values = json.loads(path.read_text())
    assert Experiment.from_dict(values=values).model.seasonality == 24
    values["model"]["seasonality"] = 12
    with pytest.raises(ValueError, match="seasonality=12"):
        Experiment.from_dict(values=values)
