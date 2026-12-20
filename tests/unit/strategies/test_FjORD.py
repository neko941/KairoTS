from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from kairots.models.CNN import CNN
from kairots.models.LSTM import LSTM
from kairots.runtime.contracts import Message
from kairots.strategies.FjORD import FjORD, _forward
from kairots.strategies.Sliced import nested_grid


def _strategy(*, model: object, **fields: Any) -> FjORD:
    strategy = FjORD(config=FjORD.Config(join_ratio=1.0, **fields))
    strategy.setup(
        experiment=SimpleNamespace(
            model=model, task=SimpleNamespace(name="Classification")
        )
    )
    return strategy


def test_ordered_dropout_lstm_equals_the_full_lstm_with_dropped_units_zeroed() -> None:
    config = LSTM.Config(
        head="Classification",
        input_channels=3,
        hidden=8,
        recurrent_layers=2,
        num_classes=4,
    )
    torch.manual_seed(0)
    full = LSTM(config=config).eval()
    sub_config = replace(config, hidden=4)
    sub = LSTM(config=sub_config).eval()
    grid = nested_grid(full=config, sub=sub_config)
    tensors: dict[str, torch.Tensor] = dict(full.named_parameters())
    batch_x = torch.randn(5, 7, 3)
    with torch.no_grad():
        sliced = _forward(
            submodel=(sub, grid), tensors=tensors, statistics={}, batch_x=batch_x
        )
        # Zero every weight reading or writing a dropped hidden unit: those units stay 0.
        for name, parameter in full.named_parameters():
            kept = torch.zeros_like(parameter, dtype=torch.bool)
            kept[torch.meshgrid(*grid[name], indexing="ij")] = True
            parameter[~kept] = 0
        sub.train(False)
        assert torch.allclose(sliced, full.classification(batch_x=batch_x), atol=1e-6)
    gates = grid["recurrent.weight_ih_l0"][0].tolist()
    assert gates == [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]


def test_fjord_trains_only_widths_up_to_p_max_and_weights_by_samples() -> None:
    config = LSTM.Config(
        head="Classification", input_channels=2, hidden=8, num_classes=3
    )
    strategy = _strategy(model=config, model_rates=(0.5, 1.0))
    strategy.select_clients(client_ids=[0, 1], current_iteration=0, seed=0)
    assert strategy.rates == {0: 0.5, 1: 1.0}
    torch.manual_seed(0)
    model = LSTM(config=strategy.submodel_config(config=config, rate=0.5))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    client = FjORD.Client(
        configs={0.5: strategy.submodel_config(config=config, rate=0.5)}, seed=0
    )
    batches = [(torch.randn(4, 6, 2), torch.randint(0, 3, (4,))) for _ in range(3)]
    client.fit(
        model=model,
        learner=None,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        batches=batches,
        epochs=1,
        device=torch.device("cpu"),
        loss_function=lambda *, prediction, target: torch.nn.functional.cross_entropy(
            prediction, target
        ),
        reference_parameters=before,
    )
    assert client.drawn == {0.5}
    assert not torch.equal(
        before["head.projection.weight"], model.state_dict()["head.projection.weight"]
    )
    global_params = {"x": torch.zeros(4)}
    strategy.norms = {0.5: {}, 1.0: {}}
    merged = super(FjORD, strategy).aggregate(
        uplinks=[
            Message(
                sender="client:0",
                receiver="server",
                tensors={"x": torch.ones(4)},
                scalars={"train_samples": 1.0},
            ),
            Message(
                sender="client:1",
                receiver="server",
                tensors={"x": torch.full((4,), 4.0)},
                scalars={"train_samples": 3.0},
            ),
        ],
        global_params=global_params,
    )
    assert torch.allclose(merged["x"], torch.full((4,), 3.25))


def test_fjord_keeps_batch_norm_statistics_per_width() -> None:
    config = CNN.Config(
        input_length=8, input_channels=2, num_classes=3, hidden_sizes=(4, 8)
    )
    strategy = _strategy(model=config, model_rates=(0.5, 1.0), assignment="fix")
    strategy.select_clients(client_ids=[0, 1], current_iteration=0, seed=0)
    global_params = dict(CNN(config=config).state_dict())
    small = strategy.build_downlink(global_params=global_params, client_id=0)
    assert "blocks.0.norm.running_mean@0.5" in small.tensors
    assert "blocks.0.norm.running_mean@1.0" not in small.tensors
    assert small.tensors["blocks.0.norm.running_mean@0.5"].shape == (2,)
    full = strategy.build_downlink(global_params=global_params, client_id=1)
    assert full.tensors["blocks.0.norm.running_mean@1.0"].shape == (4,)
    uplink = {name: value for name, value in full.tensors.items() if "@" not in name}
    uplink["blocks.0.norm.running_mean@1.0"] = torch.full((4,), 7.0)
    merged = strategy.aggregate(
        uplinks=[
            Message(
                sender="client:1",
                receiver="server",
                tensors=uplink,
                scalars={"train_samples": 2.0},
            )
        ],
        global_params=global_params,
    )
    assert torch.equal(merged["blocks.0.norm.running_mean"], torch.full((4,), 7.0))
    assert torch.equal(
        strategy.norms[0.5]["blocks.0.norm.running_mean"],
        global_params["blocks.0.norm.running_mean"],
    )


def test_fjord_distillation_needs_classification() -> None:
    strategy = FjORD(config=FjORD.Config(distill=True))
    with pytest.raises(ValueError, match="class probabilities"):
        strategy.setup(
            experiment=SimpleNamespace(
                model=LSTM.Config(), task=SimpleNamespace(name="Forecasting")
            )
        )
    with pytest.raises(ValueError, match="Scaler"):
        FjORD.Config(scale=True)


def test_fjord_updates_the_recurrent_weights_not_only_the_head() -> None:
    config = LSTM.Config(
        head="Classification",
        input_channels=2,
        hidden=8,
        num_classes=3,
        recurrent_layers=2,
    )
    strategy = FjORD(config=FjORD.Config())
    torch.manual_seed(0)
    model = LSTM(config=config)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    client = FjORD.Client(
        configs={
            w: strategy.submodel_config(config=config, rate=w) for w in (0.5, 1.0)
        },
        seed=0,
    )
    client.fit(
        model=model,
        learner=None,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.5),
        batches=[(torch.randn(4, 6, 2), torch.randint(0, 3, (4,))) for _ in range(6)],
        epochs=1,
        device=torch.device("cpu"),
        loss_function=lambda *, prediction, target: torch.nn.functional.cross_entropy(
            prediction, target
        ),
        reference_parameters=before,
    )
    for name, value in model.state_dict().items():
        assert not torch.equal(value, before[name]), name


@pytest.mark.parametrize("keep", [False, True])
def test_fjord_keeps_the_optimizer_state_only_on_request_and_at_one_width(
    keep: bool,
) -> None:
    from kairots.runtime.contracts import ClientState, Job, Result

    config = LSTM.Config(
        head="Classification", input_channels=2, hidden=8, num_classes=3
    )
    strategy = _strategy(
        model=config, model_rates=(0.5, 1.0), keep_optimizer_state=keep
    )
    loaded: list[dict[str, Any]] = []

    def update(*, job: Job, client: Any, model_config: Any) -> Result:
        loaded.append(job.state.optimizer_state)
        return Result(
            operation_id=job.operation_id,
            uplink=Message(sender="client", receiver="server", tensors={}),
            state=replace(job.state, optimizer_state={"step": len(loaded)}),
            metrics={},
            train_samples=1,
        )

    worker = SimpleNamespace(
        client_experiment=lambda *, client_id: SimpleNamespace(model=config),
        update=update,
    )
    state = ClientState()
    for rate in (0.5, 0.5, 1.0):
        job = Job(
            operation_id=(0, 0, "fit"),
            operation="fit",
            downlink=Message(
                sender="server",
                receiver="client:0",
                tensors={},
                scalars={"model_rate": rate},
            ),
            state=state,
            seed=0,
            client_id=0,
        )
        state = strategy.client_update(worker=worker, job=job).state
    # Fresh by default; kept from the previous round at the same width, fresh again
    # when the width changes.
    assert loaded == ([{}, {"step": 1}, {}] if keep else [{}, {}, {}])
    assert state.optimizer_state == ({"step": 3} if keep else {})
