from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.nn import functional

from kairots.models.CNN import CNN
from kairots.runtime.contracts import Message
from kairots.strategies.DepthFL import DepthFL, objective

CONFIG = CNN.Config(
    input_length=8,
    input_channels=2,
    num_classes=3,
    hidden_sizes=(4, 8, 16),
    exits=(0, 1),
    exit_head="bottleneck",
    inference="ensemble",
)


def _strategy(**fields: Any) -> DepthFL:
    strategy = DepthFL(
        config=DepthFL.Config(join_ratio=1.0, depths=(1, 2, 3), **fields)
    )
    strategy.setup(experiment=SimpleNamespace(model=CONFIG))
    strategy.select_clients(client_ids=[0, 1, 2], current_iteration=0, seed=0)
    return strategy


def _cross_entropy(*, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return functional.cross_entropy(prediction, target)


def test_depthfl_sends_the_first_blocks_and_their_classifiers() -> None:
    strategy = _strategy()
    assert strategy.depths == {0: 1, 1: 2, 2: 3}
    global_params = dict(CNN(config=CONFIG).state_dict())
    message = strategy.build_downlink(global_params=global_params, client_id=1)
    names = set(message.tensors)
    assert any(name.startswith("blocks.1.") for name in names)
    assert not any(name.startswith(("blocks.2.", "classifier.")) for name in names)
    assert any(name.startswith("exits.1.") for name in names)
    assert message.scalars["depth"] == 2.0
    full = strategy.build_downlink(global_params=global_params, client_id=2)
    assert set(full.tensors) == set(global_params)


def test_depthfl_objective_is_every_cross_entropy_plus_mutual_kl() -> None:
    torch.manual_seed(0)
    scores = [torch.randn(4, 3, requires_grad=True) for _ in range(3)]
    target = torch.tensor([0, 1, 2, 1])
    plain = objective(
        scores=scores, target=target, loss_function=_cross_entropy, weight=0.0
    )
    assert torch.allclose(
        plain, torch.stack([functional.cross_entropy(s, target) for s in scores]).sum()
    )
    kl = torch.stack(
        [
            functional.kl_div(
                functional.log_softmax(scores[student], -1),
                functional.softmax(scores[teacher], -1),
                reduction="batchmean",
            )
            for student in range(3)
            for teacher in range(3)
            if student != teacher
        ]
    ).sum()
    loss = objective(
        scores=scores, target=target, loss_function=_cross_entropy, weight=1.0
    )
    assert torch.allclose(loss, plain + kl / 2)
    single = objective(
        scores=scores[:1], target=target, loss_function=_cross_entropy, weight=1.0
    )
    assert torch.allclose(single, functional.cross_entropy(scores[0], target))


def test_depthfl_feddyn_corrects_weights_by_h_over_alpha() -> None:
    strategy = _strategy(alpha=0.5)
    global_params = {
        "blocks.0.convolution.weight": torch.zeros(2),
        "blocks.0.norm.running_mean": torch.zeros(2),
    }
    uplinks = [
        Message(
            sender=f"client:{c}",
            receiver="server",
            tensors={k: torch.full((2,), v) for k in global_params},
            scalars={},
        )
        for c, v in ((0, 1.0), (1, 3.0))
    ]
    merged = strategy.aggregate(uplinks=uplinks, global_params=global_params)
    # mean 2, h = -alpha * 2 holders * (2 - 0) / 3 clients, weights minus h / alpha.
    h = -0.5 * 2 * 2.0 / 3
    assert torch.allclose(
        merged["blocks.0.convolution.weight"], torch.full((2,), 2.0 - h / 0.5)
    )
    assert torch.allclose(merged["blocks.0.norm.running_mean"], torch.full((2,), 2.0))
    plain = _strategy(feddyn=False).aggregate(
        uplinks=uplinks, global_params=global_params
    )
    assert torch.allclose(plain["blocks.0.convolution.weight"], torch.full((2,), 2.0))


def test_depthfl_client_state_keeps_deeper_slices() -> None:
    model = CNN(config=CNN.Config(**{**CONFIG.__dict__, "depth": 1}))
    start = {k: v.clone() for k, v in model.state_dict().items()}
    client = DepthFL.Client(
        feddyn=True, alpha=0.1, gradient={"blocks.2.norm.weight": torch.ones(16)}
    )
    client.fit(
        model=model,
        learner=None,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        batches=[(torch.randn(4, 8, 2), torch.tensor([0, 1, 2, 0]))],
        epochs=1,
        device=torch.device("cpu"),
        loss_function=_cross_entropy,
        reference_parameters=start,
    )
    state = client.state_extra()["gradient"]
    assert torch.equal(state["blocks.2.norm.weight"], torch.ones(16))
    moved = (
        model.state_dict()["blocks.0.convolution.weight"]
        - start["blocks.0.convolution.weight"]
    )
    assert torch.allclose(state["blocks.0.convolution.weight"], -0.1 * moved)


def test_depthfl_needs_a_classifier_after_every_block() -> None:
    strategy = DepthFL(config=DepthFL.Config())
    with pytest.raises(ValueError, match="exit after every block"):
        strategy.setup(experiment=SimpleNamespace(model=CNN.Config()))
    with pytest.raises(ValueError, match="model_rates"):
        DepthFL.Config(model_rates=(0.5,))
