import math
from typing import Any

import pytest
import torch

from kairots.evaluation.AgACI import _BOA, AgACI


def test_boa_gradient_trick_matches_hand_computed_update() -> None:
    learner = _BOA(experts=2)
    experts = [0.0, 2.0]
    assert learner.weights() == [0.5, 0.5]
    aggregate = learner.predict(experts=experts)
    assert aggregate == 1.0
    learner.update(experts=experts, aggregate=aggregate, target=0.0, beta=0.05)

    eta = math.sqrt(math.log(2) / (0.95**2))
    regularized = [
        0.5 * (0.95 - eta * 0.95**2 + 1.0),
        0.5 * (-0.95 - eta * 0.95**2),
    ]
    logits = [math.log(eta) + eta * value for value in regularized]
    expected_first = 1 / (1 + math.exp(logits[1] - logits[0]))
    assert learner.weights() == pytest.approx([expected_first, 1 - expected_first])


def test_boa_single_expert_is_always_selected() -> None:
    learner = _BOA(experts=1)
    assert learner.predict(experts=[7.0]) == 7.0
    learner.update(experts=[7.0], aggregate=7.0, target=-3.0, beta=0.05)
    assert learner.weights() == [1.0]


def test_nonfinite_expert_endpoints_use_endpoint_specific_caps() -> None:
    evaluator = AgACI(
        config=AgACI.Config(gamma_grid=(0.0,), lower_cap=-100.0, upper_cap=500.0),
        loss_function=torch.nn.MSELoss(),
    )
    evaluator.aci.scores = [1.0]
    evaluator.alpha_values = [-0.1]
    bounds, lower, upper = evaluator.expert_bounds(prediction=torch.tensor([[[[0.0]]]]))
    assert bounds == [(-math.inf, math.inf)]
    assert lower == [-100.0]
    assert upper == [500.0]


def test_agaci_alpha_experts_change_only_after_observation() -> None:
    evaluator = AgACI(
        config=AgACI.Config(miscoverage=0.1, gamma_grid=(0.0, 0.1)),
        loss_function=torch.nn.MSELoss(),
    )
    assert evaluator.alpha_values == [0.1, 0.1]
    evaluator.mode = "test"
    evaluator.pending_prediction = torch.tensor([[[[0.0]]]])
    evaluator.pending_bounds = [(0.0, 1.0), (0.0, 1.0)]
    evaluator.pending_lower = [0.0, 0.0]
    evaluator.pending_upper = [1.0, 1.0]
    evaluator.pending_aggregate = (0.0, 1.0)
    evaluator.observe(
        phase="test",
        batch_x=torch.zeros((1, 1, 1)),
        batch_y=torch.tensor([[[2.0]]]),
        windows=[(0, 1)],
    )
    assert evaluator.alpha_values == pytest.approx([0.1, 0.01])


@pytest.mark.parametrize(
    "settings",
    [
        {"miscoverage": 0.0},
        {"gamma_grid": ()},
        {"gamma_grid": (-0.1,)},
        {"lower_cap": math.inf},
        {"score": "studentized"},
    ],
)
def test_invalid_agaci_settings_are_rejected(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        AgACI.Config(**settings)
