from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from torch.nn import functional

from kairots.models.CNN import CNN
from kairots.strategies.ScaleFL import ScaleFL, _parameters, objective

CONFIG = CNN.Config(
    input_length=8,
    input_channels=2,
    num_classes=3,
    hidden_sizes=(8, 16, 32, 64),
    exits=(0, 1, 2),
)


def _strategy(**fields: Any) -> ScaleFL:
    strategy = ScaleFL(config=ScaleFL.Config(join_ratio=1.0, **fields))
    strategy.setup(
        experiment=SimpleNamespace(model=CONFIG, strategy=SimpleNamespace(iterations=8))
    )
    return strategy


def test_scalefl_rounds_widths_down_and_searches_balanced_levels() -> None:
    strategy = _strategy()
    assert strategy.submodel_config(config=CONFIG, rate=0.7).hidden_sizes == (
        5,
        11,
        22,
        44,
    )
    assert strategy.splits[-1] == (1.0, 4)
    full = _parameters(config=CONFIG)
    for (rate, kept), budget in zip(
        strategy.splits[:-1], (0.125, 0.25, 0.5), strict=True
    ):
        cost = _parameters(
            config=strategy.split_config(config=CONFIG, rate=rate, kept=kept)
        )
        assert abs(cost / (budget * full) - 1) <= 0.1


def test_scalefl_sends_the_level_exits_and_gates_distillation() -> None:
    strategy = _strategy(
        search=False, model_rates=(0.5, 1.0), depths=(2, 4), distill_after=0.5
    )
    strategy.select_clients(client_ids=[0, 1], current_iteration=0, seed=0)
    global_params = dict(CNN(config=CONFIG).state_dict())
    message = strategy.build_downlink(global_params=global_params, client_id=0)
    assert message.scalars == {"model_rate": 0.5, "exits": 2.0, "distill": 0.0}
    names = set(message.tensors)
    assert any(n.startswith("exits.1.") for n in names)
    assert not any(
        n.startswith(("exits.2.", "blocks.2.", "classifier.")) for n in names
    )
    assert message.tensors["blocks.1.convolution.weight"].shape == (8, 4, 3, 3)
    strategy.select_clients(client_ids=[0, 1], current_iteration=4, seed=0)
    assert strategy.level_scalars(client_id=0)["distill"] == 1.0


def test_scalefl_objective_is_eq_5() -> None:
    torch.manual_seed(0)
    first, last = torch.randn(4, 3), torch.randn(4, 3)
    target = torch.tensor([0, 1, 2, 0])
    loss = objective(
        scores=[first, last],
        target=target,
        loss_function=lambda *, prediction, target: functional.cross_entropy(
            prediction, target
        ),
        beta=0.1,
        temperature=3.0,
    )
    kl = 9 * functional.kl_div(
        functional.log_softmax(first / 3, -1),
        functional.softmax(last / 3, -1),
        reduction="batchmean",
    )
    expected = (
        1 * (0.1 * kl + functional.cross_entropy(first, target))
        + 2 * functional.cross_entropy(last, target)
    ) / 6
    assert torch.allclose(loss, expected)
