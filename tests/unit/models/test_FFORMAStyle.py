import math

import numpy as np
import pytest
import torch

from kairots.models.FFORMAStyle import (
    FEATURES,
    FFORMAStyle,
    _softmax,
    boost,
    features,
    owa_errors,
    predict_scores,
)


def _batches(*, count: int, steps: int = 12) -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = np.random.default_rng(0)
    batches = []
    for index in range(count):
        length = int(generator.integers(40, 70))
        time = np.arange(length)
        if index % 2:
            values = (100 + 0.5 * time) * (1 + 0.3 * np.sin(2 * np.pi * time / 12))
        else:
            values = 100 + np.cumsum(generator.normal(0, 1, length))
        values = values.astype(np.float32)
        history = torch.full((80, 1), float("nan"))
        history[-(length - steps) :, 0] = torch.as_tensor(values[:-steps])
        target = torch.as_tensor(values[-steps:])[None, :, None]
        batches.append((history[None], target))
    return batches


def test_fformastyle_weighs_its_members_per_series_and_looks_forecasts_up() -> None:
    config = FFORMAStyle.Config(
        input_length=80,
        output_length=12,
        seasonality=12,
        members=("Naive", "Naive2"),
        num_trees=20,
        min_length=20,
    )
    model = FFORMAStyle(config=config)
    batches = _batches(count=12)
    loss = model.fit_batches(batches=batches)
    assert math.isfinite(loss)
    assert model.weights.shape == (12, 2)
    assert torch.allclose(model.weights.sum(dim=1), torch.ones(12))
    # Each forecast is the weighted mean of the members' forecasts of the whole series.
    history = torch.cat((batches[1][0][0, :, 0], batches[1][1][0, :, 0]))
    history = history[torch.isfinite(history)]
    naive = torch.full((12,), float(history[-1]))
    from kairots.models.Naive2 import Naive2

    naive2 = Naive2(config=Naive2.Config(output_length=12, seasonality=12)).series(
        values=history.double().numpy()
    )
    looked_up = model.forecasting(
        batch_x=torch.cat((torch.full((80 - len(history),), float("nan")), history))[
            None, :, None
        ]
    )[0, :, 0]
    # Series keep the order the batches first show them in.
    assert torch.equal(looked_up, model.forecasts[1])
    weights = model.weights[1]
    expected = weights[0] * naive + weights[1] * torch.as_tensor(naive2).float()
    assert torch.allclose(looked_up, expected, rtol=1e-5)


def test_boosting_moves_the_weight_to_the_member_with_the_lower_error() -> None:
    generator = np.random.default_rng(0)
    feature = generator.normal(size=(200, 1))
    # Member 0 is better where the feature is positive, member 1 elsewhere.
    errors = np.where(feature > 0, [[0.5, 1.5]], [[1.5, 0.5]])
    config = FFORMAStyle.Config(
        members=("Naive", "Naive2"), num_trees=50, max_depth=2, shrinkage=0.3
    )
    trees, loss = boost(features=feature, errors=errors, config=config)
    weights = _softmax(scores=predict_scores(features=feature, trees=trees))
    assert loss < 0.6
    assert (weights[feature[:, 0] > 0.2, 0] > 0.9).all()
    assert (weights[feature[:, 0] < -0.2, 1] > 0.9).all()


def test_owa_of_the_reference_is_one_and_a_perfect_member_zero() -> None:
    actual = np.array([[10.0, 11.0, 12.0], [5.0, 5.0, 5.0]])
    reference = np.array([[9.0, 9.0, 9.0], [4.0, 6.0, 5.0]])
    forecasts = np.stack((reference, actual), axis=1)
    histories = [np.arange(1.0, 10.0), np.array([5.0, 4.0, 6.0, 5.0])]
    errors = owa_errors(
        forecasts=forecasts,
        reference=reference,
        actual=actual,
        histories=histories,
        period=1,
    )
    assert np.allclose(errors[:, 0], 1.0) and np.allclose(errors[:, 1], 0.0)


def test_features_read_trend_and_season() -> None:
    time = np.arange(96.0)
    trending = features(values=10 + time, period=1)
    seasonal = features(values=10 + np.sin(2 * np.pi * time / 12), period=12)
    assert trending.shape == seasonal.shape == (len(FEATURES),)
    named = dict(zip(FEATURES, trending, strict=True))
    assert named["x_acf1"] > 0.9 and named["trend"] > 0.99
    assert math.isnan(named["seasonal_strength"])
    named = dict(zip(FEATURES, seasonal, strict=True))
    assert named["seasonal_strength"] > 0.99 and named["seas_acf1"] > 0.8
    short = features(values=np.array([1.0, 2.0, 3.0]), period=12)
    assert short.shape == (len(FEATURES),)


def test_fformastyle_rejects_unknown_or_single_members() -> None:
    with pytest.raises(ValueError, match="two or more"):
        FFORMAStyle.Config(members=("Naive",))
    with pytest.raises(ValueError, match="members must be"):
        FFORMAStyle.Config(members=("Naive", "Theta"))
    with pytest.raises(ValueError, match="names no member"):
        FFORMAStyle.Config(members=("Naive", "Naive2"), member_settings={"ETS": {}})
