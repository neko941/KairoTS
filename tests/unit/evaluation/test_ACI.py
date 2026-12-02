import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from kairots.evaluation.ACI import ACI


def _aci(**settings: Any) -> ACI:
    return ACI(config=ACI.Config(**settings), loss_function=torch.nn.MSELoss())


def test_empirical_quantile_uses_ceil_rank_without_interpolation() -> None:
    assert ACI.empirical_quantile(scores=[10.0, 1.0, 4.0, 2.0], probability=0.75) == 4.0
    assert ACI.empirical_quantile(scores=[1.0, 2.0], probability=0.0) == -math.inf
    assert ACI.empirical_quantile(scores=[1.0, 2.0], probability=1.0) == 2.0


def test_simple_update_matches_hand_computed_unclipped_recurrence() -> None:
    evaluator = _aci(miscoverage=0.1, gamma=0.2)
    assert evaluator.update_alpha(error=0) == pytest.approx(0.12)
    assert evaluator.update_alpha(error=1) == pytest.approx(-0.06)
    assert evaluator.update_alpha(error=0) == pytest.approx(-0.04)


def test_zero_gamma_keeps_a_fixed_miscoverage_level() -> None:
    evaluator = _aci(miscoverage=0.1, gamma=0.0)
    assert evaluator.update_alpha(error=1) == pytest.approx(0.1)
    assert evaluator.update_alpha(error=0) == pytest.approx(0.1)


def test_weighted_update_matches_recency_weighted_errors() -> None:
    evaluator = _aci(
        miscoverage=0.1, gamma=0.2, update_method="weighted", weighted_decay=0.5
    )
    assert evaluator.update_alpha(error=1) == pytest.approx(-0.08)
    assert evaluator.update_alpha(error=0) == pytest.approx(-0.08 + 0.2 * (0.1 - 1 / 3))


def test_intervals_and_empirical_alpha_endpoints() -> None:
    evaluator = _aci(miscoverage=0.25)
    evaluator.scores = [0.1, 0.2, 0.3, 0.4]
    prediction = torch.tensor([[[10.0]]])
    assert evaluator.prediction_interval(prediction=prediction) == pytest.approx(
        (9.7, 10.3)
    )
    evaluator.alpha_t = -0.001
    assert evaluator.prediction_interval(prediction=prediction) == (-math.inf, math.inf)
    evaluator.alpha_t = 1.001
    assert evaluator.prediction_interval(prediction=prediction) == (math.inf, -math.inf)
    evaluator.alpha_t = 0.0
    assert evaluator.prediction_interval(prediction=prediction) == pytest.approx(
        (9.6, 10.4)
    )
    evaluator.alpha_t = 1.0
    assert evaluator.prediction_interval(prediction=prediction) == (math.inf, -math.inf)


def test_cqr_score_and_interval() -> None:
    evaluator = _aci(miscoverage=0.1, score="cqr")
    experiment = SimpleNamespace(
        task=SimpleNamespace(num_quantiles=39),
        lengths=lambda: (12, 1, 0),
    )
    task = SimpleNamespace(HEAD="Quantile")
    evaluator._validate_scope(experiment=experiment, task=task, clients=[None])
    assert evaluator.expected_prediction_values == 39
    assert evaluator.quantile_indices == (1, 37)
    evaluator.scores = [0.0, 1.0, 2.0, 3.0]
    prediction = torch.arange(39, dtype=torch.float32).reshape(1, 1, 1, 39)
    assert evaluator.prediction_interval(prediction=prediction) == (-2.0, 40.0)
    assert (
        evaluator.conformity_score(
            prediction=prediction, target=torch.tensor([[[38.0]]])
        )
        == 1.0
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"miscoverage": 0.0},
        {"miscoverage": 1.0},
        {"gamma": -0.01},
        {"update_method": "other"},
        {"score": "normalised"},
        {"calibration_window": -1},
    ],
)
def test_invalid_settings_are_rejected(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ACI.Config(**settings)
