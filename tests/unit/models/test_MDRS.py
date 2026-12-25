from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from kairots import Experiment, run
from kairots.models.MDRS import MDRS
from kairots.runtime.contracts import Message
from kairots.strategies.IncFedMDRS import IncFedMDRS


def _model(**options: Any) -> MDRS:
    return MDRS(
        config=MDRS.Config(
            input_channels=3,
            reservoir_size=40,
            kept_nodes=15,
            input_scale=0.1,
            **options,
        )
    )


def test_scores_follow_the_equations_step_by_step() -> None:
    model = _model(leaking_rate=0.7, washout=4)
    series = torch.rand(60, 3, dtype=torch.float64)
    # Windows of 5 steps in batches of 4, so batch borders must not reset the state.
    batches = [(None, part) for part in series.reshape(12, 5, 3).split(4)]
    model.fit_batches(batches=batches)
    inputs, recurrent = model.input_weight.numpy(), model.recurrent_weight.numpy()
    state, states = np.zeros(40), []
    for step in series.numpy():
        state = 0.3 * state + 0.7 * np.tanh(inputs @ step + recurrent @ state)
        states.append(state[model.kept.numpy()])
    covariance = sum(np.outer(row, row) for row in states[4:])
    precision = np.linalg.inv(covariance + 1e-4 * np.eye(15))
    np.testing.assert_allclose(model.precision.numpy(), precision, rtol=1e-6)
    model.start_series()
    np.testing.assert_allclose(
        model.anomaly_scores(series=series).numpy(),
        [row @ precision @ row for row in states],
        rtol=1e-6,
    )


def test_online_updates_equal_the_batch_inverse() -> None:
    series = [(None, torch.rand(50, 1, 3, dtype=torch.float64))]
    batch, online = _model(), _model(online=True)
    batch.fit_batches(batches=series)
    online.fit_batches(batches=series)
    torch.testing.assert_close(online.precision, batch.precision, rtol=1e-7, atol=1e-6)


def test_the_reservoir_is_shared_and_never_sent() -> None:
    first, second = _model(), _model()
    assert torch.equal(first.recurrent_weight, second.recurrent_weight)
    assert not torch.equal(
        first.recurrent_weight, _model(reservoir_seed=1).recurrent_weight
    )
    assert set(first.state_dict()) == {"precision"}
    radius = torch.linalg.eigvals(first.recurrent_weight).abs().max()
    assert float(radius) == pytest.approx(0.95)
    # Edges are undirected; the two directions have their own weights.
    linked = first.recurrent_weight != 0
    assert torch.equal(linked, linked.T)
    assert int(linked.sum()) == 2 * int(40 * 39 * 0.05 / 2)


def test_the_server_adds_the_ridge_once() -> None:
    strategy = IncFedMDRS(config=IncFedMDRS.Config())
    strategy.delta = 0.5
    parts = [torch.eye(2, dtype=torch.float64) * value for value in (1.0, 2.5)]
    fitted = strategy.aggregate(
        uplinks=[
            Message(sender="c", receiver="server", tensors={"covariance": part})
            for part in parts
        ],
        global_params={"precision": torch.zeros(2, 2)},
    )
    torch.testing.assert_close(
        fitted["precision"], torch.eye(2, dtype=torch.float64) / 4
    )


def _values(*, raw: Path, root: Path, **changes: Any) -> dict[str, Any]:
    return {
        "task": {"name": "AnomalyDetection"},
        "data": {
            "source": {"name": "PSM", "raw_path": str(raw), "batch_size": 16},
            "partition": {
                "name": "DealtWindows",
                "num_clients": 3,
                "deal": "contiguous",
            },
            "split": {"name": "Predefined", "window_length": 1},
            "scaler": {"name": "MinMax"},
            "store": {"root": str(root / "prepared")},
        },
        "model": {"name": "MDRS", "reservoir_size": 40, "kept_nodes": 15},
        "strategy": {"name": "IncFedMDRS"},
        "evaluation": {
            "name": "Ranked",
            "washout": 10,
            "metric_options": {
                "PATE": {"early_buffer": 5, "delayed_buffer": 5},
                "VUSPR": {"window": 10},
            },
        },
        "runtime": {"runs_dir": str(root / "runs"), "device": "cpu"},
    } | changes


def _write_psm(*, raw: Path) -> None:
    raw.mkdir()
    random = np.random.default_rng(0)
    header = ",".join(["timestamp_(min)", *(f"feature_{i}" for i in range(25))])
    test = random.random((150, 26))
    test[80:95] += 3
    labels = np.zeros((150, 2))
    labels[80:95, 1] = 1
    for name, rows, columns in (
        ("train.csv", random.random((121, 26)), header),
        ("test.csv", test, header),
        ("test_label.csv", labels, "timestamp_(min),label"),
    ):
        np.savetxt(raw / name, rows, delimiter=",", header=columns, comments="")


def test_runs_bill_the_matrices_and_rounds_add_up(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write_psm(raw=raw)
    results = {}
    for rounds in (1, 4):
        values = _values(raw=raw, root=tmp_path / str(rounds))
        values["strategy"]["iterations"] = rounds
        results[rounds] = run(experiment=Experiment.from_dict(values=values)).rounds
    (single,) = results[1]
    assert single["uplink_bytes"] == single["downlink_bytes"] == 3 * 15 * 15 * 8
    scores = [key for key in single if "test_mean_client" in key]
    assert {key.rsplit("_", 1)[-1] for key in scores} >= {
        "auroc",
        "auprc",
        "vuspr",
        "pate",
    }
    for key in scores:
        # The last part completes the same covariance sum.
        assert results[4][-1][key] == pytest.approx(single[key], rel=1e-6)
    (auroc,) = [key for key in scores if key.endswith("mean_client_auroc")]
    assert single[auroc] > 0.9


@pytest.mark.parametrize("strategy", ["FedAvg", "Centralized", "LocalOnly"])
def test_reference_strategies_fit_with_the_estimator(
    tmp_path: Path, strategy: str
) -> None:
    raw = tmp_path / "raw"
    _write_psm(raw=raw)
    values = _values(
        raw=raw,
        root=tmp_path,
        strategy={"name": strategy, "iterations": 1},
        learner={"name": "Estimator", "epochs": 1, "chronological": True},
    )
    rows = run(experiment=Experiment.from_dict(values=values)).rounds
    scores = [
        value for key, value in rows[-1].items() if key.endswith("mean_client_auroc")
    ]
    assert scores and min(scores) > 0.9


def test_unsupported_settings_are_refused(tmp_path: Path) -> None:
    def build(**changes: Any) -> Any:
        return Experiment.from_dict(
            values=_values(raw=tmp_path, root=tmp_path, **changes)
        )

    build()
    with pytest.raises(ValueError, match="F1 needs"):
        build(evaluation={"name": "Ranked", "metrics": {"test": ["F1"]}})
    with pytest.raises(ValueError, match="AUROC needs"):
        build(evaluation={"name": "Calibrated", "metrics": {"test": ["AUROC"]}})
    with pytest.raises(ValueError, match="chronological"):
        build(strategy={"name": "FedAvg"}, learner={"name": "Estimator"})
    with pytest.raises(ValueError):
        build(strategy={"name": "IncFedMDRS", "join_ratio": 0.5})
    with pytest.raises(ValueError):
        build(task={"name": "Forecasting"})
    with pytest.raises(ValueError, match="nodes"):
        MDRS.Config(reservoir_size=10, kept_nodes=11)
