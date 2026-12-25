from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from kairots import run
from kairots.config.schema import Experiment
from kairots.registry import get
from kairots.runtime.contracts import Message
from kairots.strategies.FFTS import FFTS

SMALL: dict[str, Any] = {
    "patch_length": 8,
    "stride": 4,
    "d_model": 8,
    "d_ff": 8,
    "encoder_layers": 1,
    "attention_heads": 2,
}


@pytest.mark.parametrize("reference", ["paper", "code"])
def test_the_penalty_reads_only_trend_modules(reference: str) -> None:
    recipe = get(category="models", name="FFTS")
    model = recipe(config=recipe.Config(input_length=16, output_length=16, **SMALL))
    earlier = {key: value.clone() for key, value in model.state_dict().items()}
    client = FFTS.Client(reference=reference, alignment_weight=0.5)
    with torch.no_grad():
        model.head.weight += 1.0
    assert client.proximal_term(model=model, reference_parameters=earlier) == 0
    layer: Any = model.encoder[0]
    expert = layer.trend.experts[0].weight
    with torch.no_grad():
        expert += 2.0
    penalty = client.proximal_term(model=model, reference_parameters=earlier)
    expected = 4.0 * expert.numel() if reference == "paper" else 0.01 * 4.0
    torch.testing.assert_close(penalty.detach(), torch.tensor(0.5 * expected))


def test_trend_modules_move_a_share_of_the_way() -> None:
    strategy = FFTS(config=FFTS.Config(server_share=0.25))
    keys = ("head.weight", "encoder.0.trend.gate.1.weight")
    merged = strategy.aggregate(
        uplinks=[
            Message(
                sender=f"client:{client}",
                receiver="server",
                tensors={key: torch.full((2,), value) for key in keys},
                scalars={"train_samples": count},
            )
            for client, (value, count) in enumerate(((4.0, 3.0), (8.0, 1.0)))
        ],
        global_params={key: torch.ones(2) for key in keys},
    )
    torch.testing.assert_close(merged[keys[0]], torch.full((2,), 5.0))
    torch.testing.assert_close(merged[keys[1]], torch.full((2,), 2.0))


def _run(*, directory: Path, model: dict[str, Any], strategy: dict[str, Any]) -> Any:
    raw = directory / "raw"
    columns = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
    for number, name in enumerate(("ETTh1", "ETTh2")):
        values = np.random.default_rng(number).normal(size=(400, 7)).cumsum(0)
        days = np.datetime64("2016-07-01T00:00") + np.arange(400).astype(
            "timedelta64[h]"
        )
        lines = [
            f"{str(day).replace('T', ' ')},{','.join(f'{x:.4f}' for x in row)}"
            for day, row in zip(days, values, strict=True)
        ]
        (raw / name).mkdir(parents=True, exist_ok=True)
        (raw / name / f"{name}.csv").write_text(
            "\n".join([",".join(("date", *columns)), *lines]) + "\n"
        )
    source = {"variant": "ETTh2", "input_channels": ["OT"]}
    result = run(
        experiment=Experiment.from_dict(
            values={
                "task": {"name": "Imputation", "segment_length": 4},
                "data": {
                    "source": {
                        "name": "ETDataset",
                        "raw_path": str(raw),
                        "download": False,
                        "variant": "ETTh1",
                        "batch_size": 16,
                    },
                    "split": {
                        "name": "CompleteWindowRatio",
                        "input_length": 0,
                        "output_length": 32,
                    },
                    "store": {"root": str(directory / "prepared")},
                },
                # Two datasets with seven channels and one.
                "groups": [{}, {"data": {"source": source}}],
                "model": {"name": "FFTS", **SMALL, **model},
                "learner": {
                    "batches_per_epoch": 2,
                    "learning_rate": 0.01,
                    "max_gradient_norm": 1.0,
                },
                "strategy": {"iterations": 2, "join_ratio": 1.0, **strategy},
                "runtime": {"runs_dir": str(directory / "runs"), "device": "cpu"},
            }
        )
    )
    path = Path(result.run_dir)
    weights = torch.load(path / "checkpoints" / "final.pt", weights_only=False)
    rounds = (path / "rounds.jsonl").read_text().splitlines()
    return [json.loads(line) for line in rounds], weights


@pytest.mark.parametrize("reference", ["paper", "code"])
def test_different_datasets_train_one_model(tmp_path: Path, reference: str) -> None:
    form = {"reference": reference}
    rounds, _ = _run(directory=tmp_path, model=form, strategy={"name": "FFTS", **form})
    assert len(rounds) == 2


def test_without_alignment_it_is_fedavg(tmp_path: Path) -> None:
    off = {"name": "FFTS", "alignment_weight": 0.0, "server_share": 1.0}
    _, plain = _run(directory=tmp_path / "off", model={}, strategy=off)
    _, average = _run(
        directory=tmp_path / "average", model={}, strategy={"name": "FedAvg"}
    )
    first, second = (_tensors(saved=saved) for saved in (plain, average))
    assert first.keys() == second.keys() and first
    for key, value in first.items():
        torch.testing.assert_close(value, second[key])


def _tensors(*, saved: Any, path: str = "") -> dict[str, torch.Tensor]:
    """Every tensor of a nested checkpoint by its path."""
    if isinstance(saved, torch.Tensor):
        return {path: saved}
    if isinstance(saved, dict):
        return {
            name: tensor
            for key, value in saved.items()
            for name, tensor in _tensors(saved=value, path=f"{path}/{key}").items()
        }
    return {}
