import numpy as np
import pytest
import torch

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
