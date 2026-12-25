"""pFedCTP: layer blending, who trains, and complete runs over cities of different sizes."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from kairots import Experiment, run
from kairots.strategies.pFedCTP import blended, pFedCTP

SENSORS = {"PEMS04": 5, "PEMS08": 3, "PEMS07": 4}


def test_similar_layers_take_the_server_and_opposite_ones_move_away() -> None:
    own = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    torch.testing.assert_close(blended(own=own, received=3 * own), 3 * own)
    orthogonal = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    torch.testing.assert_close(blended(own=own, received=orthogonal), own)
    # One column agrees, one is opposite: the mean similarity is 0.
    mixed = torch.tensor([[5.0, 0.0], [0.0, -5.0]])
    torch.testing.assert_close(blended(own=own, received=mixed), own)


@pytest.fixture(autouse=True)
def small_cities(monkeypatch: pytest.MonkeyPatch) -> None:
    from kairots.data.sources.PeMS import PeMS

    monkeypatch.setattr(
        PeMS,
        "node_count",
        classmethod(lambda cls, *, config: SENSORS[config.variant]),
    )
    monkeypatch.setattr(PeMS, "remote_files", classmethod(lambda cls, *, config: ()))


def _run(*, directory: Path, evaluation: Any = None, **strategy: Any) -> Any:
    raw = directory / "raw"
    for city, sensors in SENSORS.items():
        (raw / city).mkdir(parents=True, exist_ok=True)
        generator = np.random.default_rng(sensors)
        steps = np.arange(300)[:, None, None]
        channels = 1 if city == "PEMS07" else 3
        values = 60 + 20 * np.sin(steps / 9 + np.arange(sensors)[None, :, None])
        np.savez(
            raw / city / f"{city}.npz",
            data=values + generator.normal(size=(300, sensors, channels)),
        )
        edges = "".join(f"{node},{node + 1},10\n" for node in range(sensors - 1))
        (raw / city / f"{city}.csv").write_text("from,to,cost\n" + edges)
    result = run(
        experiment=Experiment.from_dict(
            values={
                "data": {
                    "source": {
                        "name": "PeMS",
                        "raw_path": str(raw),
                        "batch_size": 8,
                        "combine": {"name": "NodeConcat"},
                    },
                    "split": {"input_length": 12, "output_length": 6},
                    "store": {"root": str(directory / "prepared")},
                },
                "groups": [
                    {
                        "data": {
                            "source": {"variant": city},
                            "split": {
                                "train_windows": 20 if city == "PEMS04" else 0,
                                "train_budget_from": "first",
                            },
                        }
                    }
                    for city in SENSORS
                ],
                "model": {"name": "STNet", "hidden": 8},
                "learner": {
                    "epochs": 1,
                    "batches_per_epoch": 5,
                    "learning_rate": 0.01,
                },
                "strategy": {"name": "pFedCTP", "iterations": 3, **strategy},
                "evaluation": evaluation or {"finetune_epochs": 2},
                "runtime": {"runs_dir": str(directory / "runs"), "device": "cpu"},
            }
        )
    )
    path = Path(result.run_dir)
    return [
        [json.loads(line) for line in (path / name).read_text().splitlines()]
        for name in ("rounds.jsonl", "clients.jsonl")
    ]


def test_cities_of_different_sizes_share_only_the_pattern(tmp_path: Path) -> None:
    rounds, clients = _run(directory=tmp_path)
    assert {row["client_id"] for row in clients} == {0, 1, 2}
    # Three cities each way, and the last round's extra transfer to the target.
    sent = [row["downlink_bytes"] for row in rounds]
    assert sent[0] == sent[1] == rounds[0]["uplink_bytes"]
    assert sent[2] == pytest.approx(sent[0] * 4 / 3)
    whole, _ = _run(directory=tmp_path / "all", shared=[])
    assert whole[0]["uplink_bytes"] > rounds[0]["uplink_bytes"]


def test_sources_only_leaves_the_target_out(tmp_path: Path) -> None:
    rounds, _ = _run(directory=tmp_path, cities="sources")
    assert all(row["selected_clients"] == [1, 2] for row in rounds)


def test_the_newcomer_copies_and_the_others_blend() -> None:
    experiment = Experiment.from_dict(values={"model": {"name": "Linear"}})
    strategy = pFedCTP(config=pFedCTP.Config(shared=(), cities="sources"))
    server = {
        key: torch.randn_like(value)
        for key, value in _parameters(experiment=experiment).items()
    }
    for client_id in (0, 1):
        state = strategy.initial_client_state(
            global_params=server, client_id=client_id, experiment=experiment
        )
        merged = strategy.client_parameters(global_params=server, state=state)
        for key, value in merged.items():
            assert torch.equal(value, server[key]) == (client_id == 0)


def _parameters(*, experiment: Any) -> dict[str, torch.Tensor]:
    from kairots.registry import get

    model = get(category="models", name=experiment.model.name)(config=experiment.model)
    return model.state_dict()


def test_wrong_target_and_prefix_are_refused(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="not one of the training clients"):
        _run(directory=tmp_path, target_client=9)
    with pytest.raises(RuntimeError, match="matches no parameter"):
        _run(directory=tmp_path, shared=["missing."])


def test_stnet_needs_a_road_graph() -> None:
    with pytest.raises(ValueError, match="road graph"):
        Experiment.from_dict(values={"model": {"name": "STNet"}})
