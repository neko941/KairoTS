"""AutoFed: what is shared, how it is averaged, and complete runs over networks of different sizes."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from kairots import Experiment, run
from kairots.runtime.contracts import ClientState, Message
from kairots.strategies.AutoFed import AutoFed

SENSORS = 7


@pytest.fixture(autouse=True)
def small_district(monkeypatch: pytest.MonkeyPatch) -> None:
    from kairots.data.sources.PeMS import PeMS

    monkeypatch.setattr(PeMS, "node_count", classmethod(lambda cls, *, config: SENSORS))
    monkeypatch.setattr(PeMS, "remote_files", classmethod(lambda cls, *, config: ()))


def _experiment(
    *, directory: Path, parts: int = 3, model: Any = None, **strategy: Any
) -> Any:
    raw = directory / "raw" / "PEMS08"
    raw.mkdir(parents=True, exist_ok=True)
    steps = np.arange(200)[:, None, None]
    values = 60 + 20 * np.sin(steps / 9 + np.arange(SENSORS)[None, :, None])
    np.savez(raw / "PEMS08.npz", data=np.repeat(values, 3, axis=2))
    edges = "".join(f"{node},{node + 1},10\n" for node in range(SENSORS - 1))
    (raw / "PEMS08.csv").write_text("from,to,cost\n" + edges)
    return Experiment.from_dict(
        values={
            "data": {
                "source": {
                    "name": "PeMS",
                    "raw_path": str(directory / "raw"),
                    "batch_size": 16,
                    "combine": {"name": "NodeConcat"},
                },
                "split": {"input_length": 6, "output_length": 3},
                "store": {"root": str(directory / "prepared")},
            },
            "groups": [
                {
                    "data": {
                        "source": {
                            "combine": {"name": "NodeConcat", "part": [index, parts]}
                        }
                    }
                }
                for index in range(parts)
            ],
            "model": {"name": "AutoFed", "hidden": 4, **(model or {})},
            "learner": {
                "epochs": 1,
                "batches_per_epoch": 3,
                "learning_rate": 0.01,
                "optimizer": {"name": "Adam", "epsilon": 0.001},
            },
            "strategy": {"name": "AutoFed", "iterations": 2, **strategy},
            "runtime": {"runs_dir": str(directory / "runs"), "device": "cpu"},
        }
    )


def _rows(*, experiment: Any) -> Any:
    path = Path(run(experiment=experiment).run_dir)
    return [
        [json.loads(line) for line in (path / name).read_text().splitlines()]
        for name in ("rounds.jsonl", "clients.jsonl")
    ]


def _shared(*, hidden: int, steps: int, features: int) -> int:
    denoiser = 2 * hidden * features * steps**2 + steps * (hidden + features)
    return denoiser + 2 * (hidden**2 + hidden)


def test_networks_of_different_sizes_share_only_the_prompt_generator(
    tmp_path: Path,
) -> None:
    experiment = _experiment(directory=tmp_path)
    sizes = [len(group.model.channel_names) for group in experiment.groups]
    assert sizes == [2, 2, 3]
    rounds, clients = _rows(experiment=experiment)
    assert {row["client_id"] for row in clients} == {0, 1, 2}
    # Every client also sends its sensor count.
    sent = 4 * 3 * _shared(hidden=4, steps=6, features=1)
    assert rounds[1]["downlink_bytes"] == sent
    assert rounds[1]["uplink_bytes"] == sent + 4 * 3
    # The first round also collects the clients' starts.
    assert rounds[0]["uplink_bytes"] == 2 * rounds[1]["uplink_bytes"]


@pytest.mark.parametrize(
    ("strategy", "model"),
    [
        ({"reference": "paper", "join_ratio": 0.5}, {"reference": "paper"}),
        ({"share_norm": True}, {}),
        ({}, {"use_denoiser": False}),
    ],
)
def test_other_forms_run(
    tmp_path: Path, strategy: Any, model: Any
) -> None:  # positional: pytest parameters
    rounds, _ = _rows(
        experiment=_experiment(directory=tmp_path, model=model, **strategy)
    )
    assert len(rounds) == 2
    if "join_ratio" in strategy:
        assert len(rounds[0]["selected_clients"]) == 2


def test_the_code_weighs_clients_by_their_sensors() -> None:
    strategy = AutoFed(config=AutoFed.Config())
    uplinks = [
        Message(
            sender="client",
            receiver="server",
            tensors={"adapter.first.weight": torch.full((2,), value)},
            scalars=scalars,
        )
        for value, scalars in ((1.0, {"sensors": 3.0}), (5.0, {"sensors": 1.0}))
    ]
    average = strategy.average(uplinks=uplinks)["adapter.first.weight"]
    assert average.tolist() == [2.0, 2.0]
    for message in uplinks:
        message.scalars = {}
    average = strategy.average(uplinks=uplinks)["adapter.first.weight"]
    assert average.tolist() == [3.0, 3.0]


@pytest.mark.parametrize("share_norm", [False, True])
def test_batch_normalization_stays_private(share_norm: bool) -> None:  # noqa: FBT001 # positional: pytest parameter
    strategy = AutoFed(config=AutoFed.Config(share_norm=share_norm))
    names = (
        "embedding",
        "encoder.0.gates.weight",
        "adapter.first.weight",
        "adapter.norm.running_mean",
        "denoiser.restore.bias",
    )
    sent = strategy.sent(parameters={name: torch.zeros(1) for name in names})
    assert ("adapter.norm.running_mean" in sent) == share_norm
    assert {"adapter.first.weight", "denoiser.restore.bias"} <= set(sent)
    assert not {"embedding", "encoder.0.gates.weight"} & set(sent)


def test_scoring_uses_the_own_or_the_last_average() -> None:
    server = {"adapter.first.weight": torch.ones(1), "embedding": torch.ones(1)}
    state = ClientState(model_state={key: 0 * value for key, value in server.items()})
    for reference, expected in (("code", 0.0), ("paper", 1.0)):
        scored = AutoFed(
            config=AutoFed.Config(reference=reference)  # pyright: ignore[reportArgumentType]
        ).client_parameters(global_params=server, state=state)
        assert scored["adapter.first.weight"].item() == expected
        assert scored["embedding"].item() == 0.0


def test_clients_with_other_shapes_are_refused(tmp_path: Path) -> None:
    experiment = _experiment(directory=tmp_path)
    experiment.groups[0].model.hidden = 8
    with pytest.raises(ValueError, match="same input length, hidden width"):
        AutoFed.validate(experiment=experiment)


@pytest.mark.parametrize("part", [[2, 2], [-1, 2], [0, 9]])
def test_impossible_parts_are_refused(
    tmp_path: Path, part: Any
) -> None:  # positional: pytest parameters
    with pytest.raises(ValueError, match="part"):
        values = _experiment(directory=tmp_path).to_dict()
        values["groups"] = []
        values["data"]["source"]["combine"]["part"] = part
        Experiment.from_dict(values=values)
