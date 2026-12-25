"""FROCKS: seeded kernels, the local fit, kernel exchange and the stopping rule."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from fixtures.paths import ROOT

from kairots import Experiment, run
from kairots.models.FROCKS import draw, logistic_regression
from kairots.registry import get
from kairots.runtime.contracts import Message
from kairots.strategies.FROCKS import FROCKS


def test_features_are_the_share_of_positive_outputs_of_each_kernel() -> None:
    model_type = get(category="models", name="FROCKS")
    model = model_type(
        config=model_type.Config(input_length=40, num_kernels=30, kernels="selected")
    )
    model.seeds[7] = -1
    series = torch.randn(3, 40, 1, generator=torch.Generator().manual_seed(0))
    result = model.features(batch_x=series)
    scaled = (series[..., 0] - series.mean(dim=1)) / series.std(dim=1, correction=0)
    for places, weights, biases, dilation, padding in draw(
        seeds=model.seeds.tolist(), steps=40
    ):
        for place, weight, bias in zip(places, weights[:, 0], biases, strict=True):
            assert abs(weight.sum()) < 1e-5
            padded = torch.nn.functional.pad(scaled, (padding, padding))
            starts = padded.shape[1] - (len(weight) - 1) * dilation
            assert 1 <= starts <= 40
            outputs = [
                (padded[:, start : start + len(weight) * dilation : dilation] @ weight)
                + bias
                for start in range(starts)
            ]
            expected = (torch.stack(outputs) > 0).float().mean(dim=0)
            torch.testing.assert_close(result[:, place], expected)
    assert not result[:, 7].any()


def test_a_kernel_depends_only_on_its_seed() -> None:
    alone = draw(seeds=[12], steps=100)[0]
    for places, weights, biases, dilation, padding in draw(
        seeds=list(range(20)), steps=100
    ):
        if 12 in places:
            index = places.tolist().index(12)
            torch.testing.assert_close(weights[index], alone[1][0])
            assert (biases[index], dilation, padding) == (alone[2][0], *alone[3:])


def test_the_local_fit_reaches_the_minimum() -> None:
    generator = torch.Generator().manual_seed(0)
    features = torch.rand(20, 50, generator=generator, dtype=torch.float64)
    labels = (features[:, 0] > 0.5).double()
    weight, bias, _ = logistic_regression(features=features, labels=labels)
    error = torch.sigmoid(features @ weight + bias) - labels
    assert (weight + features.T @ error).abs().max() < 1e-6
    assert error.sum().abs() < 1e-6


def test_the_server_averages_repeated_kernels_and_stops_when_nothing_changes() -> None:
    strategy = FROCKS(config=FROCKS.Config())
    strategy.num_kernels = 5
    start = {
        "seeds": torch.arange(5),
        "weight": torch.zeros(5),
        "bias": torch.zeros(1),
    }
    uplinks = [
        Message(
            sender=f"client:{index}",
            receiver="server",
            tensors={
                "seeds": torch.tensor(seeds),
                "weight": torch.tensor(weights),
                "bias": torch.tensor([bias]),
            },
        )
        for index, (seeds, weights, bias) in enumerate(
            [([9, 2], [1.0, -4.0], 1.0), ([4, 9], [3.0, 2.0], 3.0)]
        )
    ]
    first = strategy.aggregate(uplinks=uplinks, global_params=start)
    assert first["seeds"].tolist() == [2, 4, 9, -1, -1]
    assert first["weight"].tolist() == [-4.0, 3.0, 1.5, 0.0, 0.0]
    assert first["bias"].tolist() == [2.0]
    assert not strategy.finished
    downlink = strategy.build_downlink(global_params=first, client_id=0)
    assert downlink.tensors["seeds"].tolist() == [2, 4, 9]
    second = strategy.aggregate(uplinks=uplinks, global_params=first)
    # The official intercept keeps the previous one: (2 + 1 + 3) / 2.
    assert second["bias"].tolist() == [3.0]
    assert strategy.finished


def experiment(*, directory: Path, **changes: dict[str, Any]) -> Experiment:
    path = ROOT / "configs/examples/classification/FROCKS-SelfRegulationSCP1.json"
    values = json.loads(path.read_text(encoding="utf-8"))
    values["data"]["source"].update(raw_path=str(directory / "raw"), download=False)
    values["data"]["store"]["root"] = str(directory / "datasets")
    values["runtime"].update(device="cpu", runs_dir=str(directory / "runs"))
    for section, change in {"model": {"num_kernels": 42}, **changes}.items():
        values[section].update(change)
    return Experiment.from_dict(values=values)


def test_a_run_ends_when_the_kernels_stay_the_same(workspace_tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    steps = torch.arange(896.0)
    for fold in ("TRAIN", "TEST"):
        lines = ["@classLabel true low high", "@data"]
        for sample in range(40):
            label = sample % 2
            series = torch.sin(steps * (0.1 + 0.9 * label))
            series = series + 0.2 * torch.randn(896, generator=generator)
            # Only the first of the six channels carries the class.
            row = ",".join(f"{value:.3f}" for value in series.tolist())
            rest = ",".join(["0"] * 896)
            lines.append(":".join([row, *[rest] * 5, ("low", "high")[label]]))
        path = (
            workspace_tmp_path / f"raw/SelfRegulationSCP1/SelfRegulationSCP1_{fold}.ts"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = experiment(
        directory=workspace_tmp_path, evaluation={"interval": 7, "finetune_epochs": 1}
    )
    rounds = run(experiment=config).rounds
    assert 2 <= len(rounds) < 100
    # 4 clients send 42 // 4 kernels: an int64 seed and a float32 weight each, and
    # one float32 intercept.
    assert all(row["uplink_bytes"] == 4 * (10 * (8 + 4) + 4) for row in rounds)
    # Nothing but the scalar goes down before the first aggregation.
    assert rounds[0]["downlink_bytes"] == 4 * 4
    assert rounds[1]["downlink_bytes"] <= 4 * (40 * (8 + 4) + 4 + 4)
    last = rounds[-1]
    assert last["generalization_test_pooled_accuracy"] > 0.8
    assert "finetuned_test_pooled_accuracy" in last


def test_the_strategy_and_the_selected_kernels_need_each_other(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="kernels"):
        experiment(directory=tmp_path, model={"kernels": "shared"})
    with pytest.raises(ValueError, match="kernels"):
        experiment(directory=tmp_path, strategy={"name": "FedAvg"})
    # The naive form: one kernel set, any gradient strategy.
    experiment(
        directory=tmp_path,
        model={"kernels": "shared"},
        strategy={"name": "FedAvg"},
        learner={"name": "Gradient", "learning_rate": 0.001},
    )
