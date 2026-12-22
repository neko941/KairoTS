from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from integration.tasks.test_Classification import _config, _raw
from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run

EXITS = {"name": "CNN", "hidden_sizes": [4, 8, 16, 32], "exits": [0, 1, 2]}
CASES = {
    "FjORD-LSTM": (
        {"name": "LSTM", "head": "Classification", "hidden": 8},
        {"name": "FjORD", "distill": True},
    ),
    "FjORD-CNN": ({"name": "CNN", "hidden_sizes": [4, 8]}, {"name": "FjORD"}),
    "eFD": ({"name": "CNN", "hidden_sizes": [4, 8]}, {"name": "eFD"}),
    "FjORD+eFD-LSTM": (
        {"name": "LSTM", "head": "Classification", "hidden": 8},
        {"name": "eFD", "variant": "FjORD+eFD"},
    ),
    "DepthFL": (
        {**EXITS, "exit_head": "bottleneck", "inference": "ensemble"},
        {"name": "DepthFL"},
    ),
    "ScaleFL": (EXITS, {"name": "ScaleFL", "distill_after": 0.5}),
    "NeFL": (
        {
            "name": "Transformer",
            "head": "Classification",
            "d_model": 8,
            "d_ff": 16,
            "attention_heads": 2,
            "encoder_layers": 2,
            "step_sizes": True,
        },
        {
            "name": "NeFL",
            "model_rates": [0.5, 1.0],
            "submodel_layers": [[0], [0, 1]],
            "flex": 1,
        },
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_submodel_strategy_runs(case: str, workspace_tmp_path: Path) -> None:
    model, strategy = CASES[case]
    config: dict[str, Any] = _config(
        root=workspace_tmp_path, raw=_raw(root=workspace_tmp_path / "raw")
    )
    config["data"]["partition"] = {"name": "IID", "num_clients": 4, "seed": 0}
    config["model"] = model
    config["strategy"] = {**strategy, "iterations": 2, "join_ratio": 1.0}
    # Checkpoints save the strategy's state, so it must pickle (as the CLI runs it).
    config["runtime"]["save_checkpoints"] = True
    result = run(experiment=Experiment.from_dict(values=config))
    last = result.rounds[-1]
    assert 0.0 <= last["generalization_test_pooled_accuracy"] <= 1.0
    assert 0 < last["uplink_bytes"]


def _run(
    *,
    root: Path,
    strategy: dict[str, Any],
    epochs: int,
    adam: bool = False,
    model: dict[str, Any] | None = None,
) -> list[float]:
    """Pooled test cross-entropy per round of a small model on synthetic BasicMotions."""
    config: dict[str, Any] = _config(root=root, raw=_raw(root=root / "raw"))
    config["data"]["partition"] = {"name": "IID", "num_clients": 4, "seed": 0}
    config["model"] = model or {
        "name": "LSTM",
        "head": "Classification",
        "hidden": 8,
    }
    config["learner"] = {
        "name": "Gradient",
        "epochs": epochs,
        "learning_rate": 0.01 if adam else 0.1,
        "optimizer": {"name": "Adam"}
        if adam
        else {"name": "SGD", "momentum": 0.0, "weight_decay": 0.0},
    }
    config["strategy"] = {**strategy, "join_ratio": 1.0}
    result = run(experiment=Experiment.from_dict(values=config))
    return [row["generalization_test_pooled_crossentropy"] for row in result.rounds]


def test_fjord_at_full_width_is_fedavg(workspace_tmp_path: Path) -> None:
    """With one width of 1.0 and no extras, FjORD's slicing and aggregation reduce to FedAvg."""
    fjord = _run(
        root=workspace_tmp_path / "fjord",
        strategy={
            "name": "FjORD",
            "model_rates": [1.0],
            "distill": False,
            "mask": False,
            "scale": False,
            "static_norm": False,
            "iterations": 2,
        },
        epochs=2,
    )
    fedavg = _run(
        root=workspace_tmp_path / "fedavg",
        strategy={"name": "FedAvg", "iterations": 2},
        epochs=2,
    )
    assert fjord == pytest.approx(fedavg, rel=1e-6)


def test_fjord_at_full_width_is_fedavg_on_xlstm(workspace_tmp_path: Path) -> None:
    """The same reduction on xLSTM, with both an mLSTM and an sLSTM block."""
    model = {
        "name": "xLSTM",
        "head": "Classification",
        "input_length": 100,
        "input_channels": 6,
        "num_classes": 4,
        "d_model": 8,
        "d_ff": 16,
        "heads": 2,
        "encoder_layers": 2,
        "slstm_at": [1],
    }
    strategy = {
        "name": "FjORD",
        "model_rates": [1.0],
        "distill": False,
        "mask": False,
        "scale": False,
        "static_norm": False,
        "iterations": 2,
    }
    fjord = _run(
        root=workspace_tmp_path / "fjord",
        strategy=strategy,
        epochs=2,
        model=model,
    )
    fedavg = _run(
        root=workspace_tmp_path / "fedavg",
        strategy={"name": "FedAvg", "iterations": 2},
        epochs=2,
        model=model,
    )
    assert fjord == pytest.approx(fedavg, rel=1e-6)


@pytest.mark.parametrize("strategy", ["FjORD", "eFD"])
def test_ordered_dropout_lstm_learns(strategy: str, workspace_tmp_path: Path) -> None:
    """Enough local steps lower the test loss of the Ordered Dropout LSTM (FjORD, FjORD+eFD)."""
    losses = _run(
        root=workspace_tmp_path,
        strategy={"name": strategy, "iterations": 4}
        | ({"variant": "FjORD+eFD"} if strategy == "eFD" else {}),
        epochs=5,
        adam=True,
    )
    assert losses[-1] < losses[0] - 0.05, losses
