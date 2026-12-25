"""REFOL: drift test, graph weights and complete streamed runs."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from kairots import Experiment, run
from kairots.strategies.REFOL import REFOL, kl_divergence, road_adjacency


def test_divergence_ignores_the_level_and_grows_with_the_shape() -> None:
    window = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    assert kl_divergence(window=window, previous=5 * window) == 0.0
    expected = float(
        (window / 6 * ((window / 6) / torch.tensor([0.5, 1 / 3, 1 / 6])).log()).sum()
    )
    assert kl_divergence(window=window, previous=window.flip(0)) == pytest.approx(
        expected, abs=1e-7
    )


def test_roads_are_directed_and_far_sensors_are_cut() -> None:
    adjacency = road_adjacency(
        edges=[[0, 1, 1.0], [1, 2, 100.0]], count=3, threshold=0.1
    )
    assert adjacency.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


@pytest.mark.parametrize("reference", ["paper", "code"])
@pytest.mark.parametrize("layers", [1, 2, 3])
def test_graph_weights_follow_the_two_normalizations(
    reference: str, layers: int
) -> None:
    strategy = REFOL(config=REFOL.Config(reference=reference, graph_layers=layers))
    # Client 1 is not a member; 0 points to 2.
    strategy.adjacency = torch.tensor(
        [[1.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
    )
    weights = strategy.graph_weights(members=[0, 2])
    full = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    degree = full.sum(0)
    layer = full / np.sqrt(np.outer(degree, degree))
    if reference == "code":
        layer /= layer.sum(0)
    product = np.eye(3)
    for _ in range(layers):
        product = product @ layer
    np.testing.assert_allclose(
        weights.numpy(), product[:, 2] / product[:, 2].sum(), atol=1e-12
    )


def _experiment(*, directory: Path, **strategy: Any) -> Experiment:
    raw = directory / "raw" / "PEMS08"
    if not raw.exists():
        raw.mkdir(parents=True)
        generator = np.random.default_rng(0)
        steps = np.arange(400)[:, None, None]
        values = 60 + 20 * np.sin(steps / 9 + np.arange(4)[None, :, None])
        np.savez(
            raw / "PEMS08.npz",
            data=values + generator.normal(size=(400, 4, 3)),
        )
        (raw / "PEMS08.csv").write_text("from,to,cost\n0,1,10\n1,2,20\n2,3,400\n")
    return Experiment.from_dict(
        values={
            "strategy": {"name": "REFOL", "iterations": 30, **strategy},
            "training": {"name": "Stream", "scored_rounds": 10},
            "data": {
                "source": {
                    "name": "PeMS",
                    "raw_path": str(raw.parent),
                    "batch_size": 1,
                },
                "partition": {"name": "PerNode", "nodes": (0, 1, 2, 3)},
                "split": {"input_length": 12, "output_length": 2},
                "store": {"root": str(directory / "prepared")},
            },
            "model": {"name": "GRU", "hidden": 8, "recurrent_layers": 1},
            "learner": {
                "name": "Gradient",
                "epochs": 5,
                "learning_rate": 0.001,
                "optimizer": {"name": "SGD"},
            },
            "evaluation": {"interval": 30},
            "runtime": {"runs_dir": str(directory / "runs"), "device": "cpu"},
        }
    )


@pytest.fixture(autouse=True)
def four_sensors(monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic district has 4 sensors."""
    from kairots.data.sources.PeMS import PeMS

    monkeypatch.setattr(PeMS, "node_count", classmethod(lambda cls, *, config: 4))
    monkeypatch.setattr(PeMS, "remote_files", classmethod(lambda cls, *, config: ()))


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"reference": "code"},
        {"aggregation": "none"},
        {"participation": "random", "join_ratio": 0.5},
        {"aggregation": "average"},
        {"participation": "random", "join_ratio": 0.5, "aggregation": "average"},
    ],
)
def test_a_stream_scores_every_client_and_bills_participants(
    tmp_path: Path, options: Any
) -> None:
    result = run(experiment=_experiment(directory=tmp_path, **options))
    rounds = result.rounds
    size = 4 * sum(
        value.numel() for value in torch.nn.GRU(3, 8).state_dict().values()
    ) + 4 * (8 * 6 + 6)
    drift = options.get("participation") != "random"
    for row in rounds:
        members = len(row["selected_clients"])
        sent = 0 if options.get("aggregation") == "none" else size
        assert row["downlink_bytes"] == members * sent
        assert row["uplink_bytes"] == members * (sent + 4 * drift)
        assert row["stream_rmse"] >= row["stream_mae"] > 0
    assert len(rounds[0]["selected_clients"]) == (4 if drift else 2)
    clients = [
        json.loads(line)
        for line in (Path(result.run_dir) / "clients.jsonl").read_text().splitlines()
    ]
    assert all("stream_mse" in row for row in clients)
    summary = json.loads((Path(result.run_dir) / "summary.json").read_text())
    last = [row["stream_rmse"] for row in rounds[-10:]]
    assert summary["stream"]["stream_rmse"] == pytest.approx(sum(last) / 10)


def test_a_high_threshold_keeps_the_first_models(tmp_path: Path) -> None:
    rounds = run(experiment=_experiment(directory=tmp_path, threshold=10.0)).rounds
    assert [len(row["selected_clients"]) for row in rounds] == [4] + [0] * 29
    assert rounds[-1]["communication_bytes"] == 0


def test_settings_that_cannot_work_are_refused(tmp_path: Path) -> None:
    values = _experiment(directory=tmp_path).to_dict()
    values["training"]["history"] = 3
    with pytest.raises(ValueError, match="training.history"):
        Experiment.from_dict(values=values)
    values["training"] = None
    with pytest.raises(ValueError, match="training.name"):
        Experiment.from_dict(values=values)
