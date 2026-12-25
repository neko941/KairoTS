"""FeDaL: the two decompositions, the core-set, the server's steps, and complete runs over different datasets."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from kairots import Experiment, run
from kairots.models.FeDaL import FeDaL as Model
from kairots.runtime.contracts import Message
from kairots.strategies.FeDaL import (
    BIAS,
    CORESET,
    FeDaL,
    distill,
    moving_decompose,
    perturb,
    phase_decompose,
    sample,
)

SMALL: dict[str, Any] = {
    "d_model": 8,
    "d_ff": 8,
    "encoder_layers": 1,
    "attention_heads": 2,
}


def test_moving_parts_add_up_to_the_tokens() -> None:
    tokens = torch.randn(2, 3, 9, 4)
    trend, seasonal = moving_decompose(tokens=tokens, period=4)
    torch.testing.assert_close(trend + seasonal, tokens)
    # The window of patch 4 covers patches 2 to 5.
    torch.testing.assert_close(trend[:, :, 4], tokens[:, :, 2:6].mean(2))


def test_phase_parts_recover_a_periodic_series() -> None:
    wave = torch.tensor([1.0, -2.0, 4.0, -3.0]).repeat(4)
    tokens = (wave + 10)[None, None, :, None]
    trend, seasonal = phase_decompose(tokens=tokens, period=4)
    torch.testing.assert_close(trend[0, 0, 2:-2, 0], torch.full((12,), 10.0))
    torch.testing.assert_close(seasonal[0, 0, 2:-2, 0], wave[2:-2])
    assert not trend[:, :, :2].any() and not seasonal[:, :, -2:].any()
    short = phase_decompose(tokens=tokens[:, :, :4], period=4)
    assert not short[0].any() and not short[1].any()


def test_noise_keeps_the_phases() -> None:
    windows = torch.randn(3, 1, 16, 1, dtype=torch.float64)
    torch.testing.assert_close(perturb(windows=windows, scale=0.0), windows)
    assert not torch.allclose(perturb(windows=windows, scale=0.5), windows)


def test_a_sample_puts_the_masked_patches_back() -> None:
    whole = torch.arange(24.0).view(2, 6, 2)
    hidden = whole > 11
    batch = (whole.masked_fill(hidden, 0), whole.masked_fill(~hidden, torch.nan))
    rows = sample(batches=[batch], size=3)
    assert rows.shape == (3, 6, 1)
    torch.testing.assert_close(rows[1, :, 0], whole[0, :, 1])


@pytest.mark.parametrize("alignment", ["latent", "gradient", "output"])
@pytest.mark.parametrize("reference", ["paper", "code"])
def test_core_sets_have_their_size_and_leave_the_model_alone(
    alignment: Any, reference: Any
) -> None:
    torch.manual_seed(0)
    model = Model(
        config=Model.Config(input_length=32, patch_length=8, stride=8, **SMALL)
    )
    before = {key: value.clone() for key, value in model.state_dict().items()}
    config = FeDaL.Config(coreset_size=5, alignment=alignment, reference=reference)
    coreset = distill(model=model, real=torch.randn(6, 32, 1), config=config)
    assert coreset.shape == (5, 32, 1) and coreset.isfinite().all()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])


@pytest.mark.parametrize(("reference", "share"), [("paper", 1.0), ("code", 0.25)])
def test_the_correction_adds_past_drifts(reference: Any, share: float) -> None:
    strategy = FeDaL(
        config=FeDaL.Config(reference=reference, use_bias=False, use_coreset=False)
    )
    strategy.population = 4
    server, drift = torch.zeros(2), torch.zeros(2)
    for uploads in ([1.0, 3.0], [2.0, -5.0]):
        models = [server + value for value in uploads]
        counts = [1.0, 3.0]
        merged = strategy.aggregate(
            uplinks=[
                Message(
                    sender=f"client:{client}",
                    receiver="server",
                    tensors={"weight": model},
                    scalars={"train_samples": count},
                )
                for client, (model, count) in enumerate(
                    zip(models, counts, strict=True)
                )
            ],
            global_params={"weight": server},
        )["weight"]
        weights = [0.25, 0.75] if reference == "paper" else [0.5, 0.5]
        mean = sum(weight * model for weight, model in zip(weights, models))
        # s / beta is minus the running sum of the drifts.
        drift = drift + share * sum(uploads)
        torch.testing.assert_close(merged, mean + drift)
        server = merged


def _run(*, directory: Path, **strategy: Any) -> Any:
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
    result = run(
        experiment=Experiment.from_dict(
            values={
                "task": {
                    "name": "MaskedPatches",
                    "patch_length": 8,
                    "stride": 8,
                    "revin": False,
                },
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
                        "input_length": 32,
                        "output_length": 1,
                    },
                    "store": {"root": str(directory / "prepared")},
                },
                # Two datasets with seven channels and one.
                "groups": [
                    {},
                    {
                        "data": {
                            "source": {"variant": "ETTh2", "input_channels": ["OT"]}
                        }
                    },
                ],
                "model": {"name": "FeDaL", "patch_length": 8, "stride": 8, **SMALL},
                "learner": {
                    "epochs": 2,
                    "batches_per_epoch": 2,
                    "learning_rate": 0.01,
                    "optimizer": {"name": "SGD"},
                },
                "strategy": {
                    "name": "FeDaL",
                    "iterations": 2,
                    "join_ratio": 1.0,
                    "coreset_size": 6,
                    "server_epochs": 1,
                    # The correction as printed moves by the sum of both clients' updates.
                    **strategy,
                },
                "runtime": {"runs_dir": str(directory / "runs"), "device": "cpu"},
            }
        )
    )
    path = Path(result.run_dir)
    return [
        json.loads(line)
        for line in (path / "rounds.jsonl").read_text().split("\n")
        if line
    ]


@pytest.mark.parametrize("reference", ["paper", "code"])
def test_different_datasets_train_one_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference: str
) -> None:
    jobs, update = [], FeDaL.client_update

    def recorded(self: Any, *, worker: Any, job: Any) -> Any:
        result = update(self, worker=worker, job=job)
        jobs.append((job, result))
        return result

    monkeypatch.setattr(FeDaL, "client_update", recorded)
    rounds = _run(directory=tmp_path, reference=reference)
    assert len(rounds) == 2
    assert [job.operation for job, _ in jobs] == ["warm-up"] * 2 + ["fit"] * 4
    warm, first = jobs[0], jobs[2]
    # The warm-up sends the bias alone; its model is thrown away and its bias state kept.
    assert set(warm[1].uplink.tensors) == {BIAS}
    assert set(first[0].downlink.tensors) == set(warm[0].downlink.tensors) | {BIAS}
    for key, value in warm[0].downlink.tensors.items():
        assert torch.equal(first[0].downlink.tensors[key], value)
    assert torch.equal(
        first[0].state.extra["averages"], warm[1].state.extra["averages"]
    )
    assert first[1].uplink.tensors[CORESET].shape == (6, 32, 1)
    # Round 0 also carries the warm-up both ways.
    assert rounds[0]["uplink_bytes"] > rounds[1]["uplink_bytes"]


def test_without_every_part_it_is_fedavg(tmp_path: Path) -> None:
    off = {"use_bias": False, "use_correction": False, "use_coreset": False}
    plain = _run(directory=tmp_path / "off", **off)
    average = _run(directory=tmp_path / "average", **off, alignment_weight=0.0)
    assert plain[-1]["uplink_bytes"] == average[-1]["uplink_bytes"]
    bias = _run(directory=tmp_path / "bias", **{**off, "use_bias": True})
    assert bias[-1]["uplink_bytes"] == plain[-1]["uplink_bytes"] + 2 * 8 * 4


def test_the_code_form_needs_an_even_period() -> None:
    with pytest.raises(ValueError, match="even"):
        FeDaL.Config(reference="code", period=3)
