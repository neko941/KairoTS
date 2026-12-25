from types import SimpleNamespace

import pytest
import torch
from torch import nn

from kairots.runtime.contracts import ClientState
from kairots.strategies.FedA2L import FedA2L


def test_config_rejects_invalid_tuning_parameters() -> None:
    with pytest.raises(ValueError, match="bounds"):
        FedA2L.Config(learning_rate_lower_bound=0.1, learning_rate_upper_bound=0.01)
    with pytest.raises(ValueError, match="tuning_interval must be >= 1"):
        FedA2L.Config(tuning_interval=0)
    with pytest.raises(ValueError, match="swin must be >= 2"):
        FedA2L.Config(swin=1)
    with pytest.raises(ValueError, match="start_tuning must be >= 3"):
        FedA2L.Config(start_tuning=2)


def test_exchange_records_layer_metrics_and_adapts_saved_optimizer_rate() -> None:
    strategy = FedA2L(
        config=FedA2L.Config(start_tuning=3, swin=2, topology="FullyConnected")
    )

    def result(round_index: int) -> SimpleNamespace:
        return SimpleNamespace(
            operation_id=(round_index, 0, "fit"),
            state=ClientState(
                model_state={"linear.weight": torch.tensor([0.8])},
                optimizer_state={
                    "param_groups": [
                        {
                            "name": "linear",
                            "lr": 0.01,
                            "base_learning_rate": 0.01,
                        }
                    ]
                },
                extra={"feda2l": {"wds": {"linear": 0.2}}},
            ),
        )

    updated = result(0)
    strategy.exchange(results=[updated])
    updated.operation_id = (1, 0, "fit")
    strategy.exchange(results=[updated])
    updated.operation_id = (2, 0, "fit")
    strategy.exchange(results=[updated])
    assert updated.state.optimizer_state["param_groups"][0]["lr"] == 0.01
    updated.operation_id = (3, 0, "fit")
    strategy.exchange(results=[updated])

    metrics = updated.state.extra["feda2l"]
    assert metrics["history"]["linear"]["wds"] == [0.2, 0.2, 0.2]
    assert metrics["history"]["linear"]["crs"] == [1.0, 1.0, 1.0]
    rate = updated.state.optimizer_state["param_groups"][0]["lr"]
    assert (
        strategy.config.learning_rate_lower_bound
        <= rate
        <= strategy.config.learning_rate_upper_bound
    )


def test_exchange_tunes_from_history_before_the_current_round() -> None:
    strategy = FedA2L(
        config=FedA2L.Config(start_tuning=3, swin=3, topology="FullyConnected")
    )
    result = SimpleNamespace(
        operation_id=(3, 0, "fit"),
        state=ClientState(
            model_state={"linear.weight": torch.tensor([0.0])},
            optimizer_state={
                "param_groups": [
                    {"name": "linear", "lr": 0.01, "base_learning_rate": 0.01}
                ]
            },
            extra={
                "feda2l": {
                    "wds": {"linear": 20.0},
                    "history": {
                        "linear": {
                            "wds": [1.0, 2.0, 4.0],
                            "crs": [0.1, 0.2, 0.9],
                        }
                    },
                }
            },
        ),
    )
    peer = SimpleNamespace(
        operation_id=(3, 1, "fit"),
        state=ClientState(
            model_state={"linear.weight": torch.tensor([2.0])},
            extra={"feda2l": {"wds": {}}},
        ),
    )
    old_wds = torch.tensor([1.0, 2.0, 4.0])
    old_crs = torch.tensor([0.1, 0.2, 0.9])

    def expected_rate(wds: torch.Tensor, crs: torch.Tensor) -> float:
        scores = [
            (values[-1] - values.mean()) / (values.std() + 1e-6)
            for values in (wds, crs)
        ]
        ratio = 0.6 * torch.exp(scores[0]) + 0.4 * torch.exp(scores[1])
        return float(0.01 * (1 + torch.tanh(torch.log(ratio))))

    expected = expected_rate(old_wds, old_crs)
    including_current = expected_rate(
        torch.tensor([2.0, 4.0, 20.0]), torch.tensor([0.2, 0.9, 0.0])
    )
    strategy.exchange(results=[result, peer])

    metrics = result.state.extra["feda2l"]
    rate = result.state.optimizer_state["param_groups"][0]["lr"]
    assert rate == pytest.approx(expected)
    assert rate != pytest.approx(including_current)
    assert metrics["history"]["linear"]["wds"] == [1.0, 2.0, 4.0, 20.0]
    assert metrics["history"]["linear"]["crs"] == [0.1, 0.2, 0.9, 0.0]


def test_optimizer_groups_weights_and_biases_by_layer() -> None:
    strategy = FedA2L(config=FedA2L.Config())
    learner = SimpleNamespace(
        config=SimpleNamespace(
            learning_rate=0.01,
            optimizer=SimpleNamespace(name="SGD", weight_decay=0.0, momentum=0.0),
            fused_optimizer=False,
        )
    )
    model = nn.Sequential(nn.Linear(2, 1))
    optimizer = strategy.Client(
        settings=strategy.config, state=ClientState()
    ).build_optimizer(learner=learner, model=model)
    assert optimizer.param_groups[0]["name"] == "0"
    assert {id(parameter) for parameter in optimizer.param_groups[0]["params"]} == {
        id(parameter) for parameter in model.parameters()
    }
    assert optimizer.param_groups[0]["lr"] == 0.01
