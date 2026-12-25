from __future__ import annotations

import numpy as np
import pytest
import torch

from kairots.layers.HistogramTrees import build_tree, cuts_for
from kairots.models.XGBoost import XGBoost


def test_histogram_boosting_matches_xgboost_on_small_regression_data() -> None:
    xgb = pytest.importorskip("xgboost")
    generator = torch.Generator().manual_seed(4)
    batch_x = torch.randn(32, 3, 1, generator=generator)
    batch_y = (
        2 * batch_x[:, 0, 0] - batch_x[:, 1, 0].square() + 0.3 * batch_x[:, 2, 0]
    ).reshape(32, 1, 1)
    features = batch_x.numpy().reshape(32, -1)
    labels = batch_y.numpy().reshape(32)
    dtrain = xgb.DMatrix(features, label=labels)
    reference = xgb.train(
        {"objective": "reg:squarederror", "max_depth": 2, "eta": 0.3, "seed": 0},
        dtrain,
        num_boost_round=12,
    )
    model = XGBoost(
        config=XGBoost.Config(
            input_length=3,
            output_length=1,
            input_channels=1,
            num_trees=12,
            max_depth=2,
            shrinkage=0.3,
        )
    )
    model.fit(batch_x=batch_x, batch_y=batch_y)
    prediction = model(batch_x=batch_x).detach().numpy().reshape(32)
    reference_prediction = reference.predict(dtrain)
    np.testing.assert_allclose(prediction, reference_prediction, atol=1e-5, rtol=1e-5)


def test_histogram_boosting_routes_missing_values_and_keeps_finite_predictions() -> (
    None
):
    batch_x = torch.tensor([[[0.0], [1.0]], [[float("nan")], [2.0]], [[2.0], [3.0]]])
    batch_y = torch.tensor([[[0.0]], [[1.0]], [[2.0]]])
    model = XGBoost(
        config=XGBoost.Config(
            input_length=2,
            output_length=1,
            input_channels=1,
            num_trees=2,
            max_depth=1,
        )
    )
    model.fit(batch_x=batch_x, batch_y=batch_y)
    assert model(batch_x=batch_x).isfinite().all()


def test_xgboost_fits_and_round_trips_state() -> None:
    from kairots.models.XGBoost import XGBoost

    generator = torch.Generator().manual_seed(0)
    batch_x = torch.randn(64, 4, 2, generator=generator)
    batch_y = batch_x[:, -2:, :] * 2 + 0.5
    config = XGBoost.Config(
        input_length=4, output_length=2, input_channels=2, num_trees=20, max_depth=2
    )
    model = XGBoost(config=config)
    assert torch.equal(model(batch_x=batch_x[:3]), torch.zeros(3, 2, 2))
    model.fit(batch_x=batch_x, batch_y=batch_y)
    prediction = model(batch_x=batch_x[:3])
    error = torch.mean((prediction - batch_y[:3]) ** 2).item()
    assert error < 0.1 * torch.mean(batch_y[:3] ** 2).item()
    restored = XGBoost(config=config)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(batch_x=batch_x[:3]), prediction)
    size = model.booster.numel()
    model.fit(batch_x=batch_x, batch_y=batch_y)
    assert model.booster.numel() > size


def test_a_split_is_scored_on_the_rows_it_separates() -> None:
    def gain(*, gradient: np.ndarray, left: np.ndarray) -> float:
        return sum(
            gradient[side].sum() ** 2 / (side.sum() + 1) for side in (left, ~left)
        )

    for seed in range(20):
        generator = np.random.default_rng(seed)
        # Repeated integers put many values exactly on a cut.
        features = generator.integers(0, 60, (200, 1)).astype(np.float64)
        gradient = generator.normal(size=200)
        cuts = cuts_for(features=features, bins=16)
        root = build_tree(
            features=features,
            gradient=gradient,
            cuts=cuts,
            max_depth=1,
            learning_rate=1.0,
        )[0]
        best = max(
            gain(gradient=gradient, left=features[:, 0] <= cut) for cut in cuts[0]
        )
        chosen = gain(gradient=gradient, left=features[:, 0] <= root["threshold"])
        assert chosen == pytest.approx(best)
