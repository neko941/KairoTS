"""FedVAR: one server step, its requirements and complete runs."""

from pathlib import Path
from typing import Any

import pytest
import torch

from kairots import Experiment, run
from kairots.runtime.contracts import Message
from kairots.strategies.FedVAR import FedVAR


def _uplink(*, gradient: torch.Tensor, count: int) -> Message:
    return Message(
        sender="client:0",
        receiver="server",
        tensors={"gradient": gradient},
        scalars={"train_samples": float(count)},
    )


@pytest.mark.parametrize(
    ("weighting", "expected"), [("samples", 0.25), ("uniform", 0.5)]
)
def test_the_server_steps_along_the_weighted_gradients(
    weighting: Any, expected: float
) -> None:
    strategy = FedVAR(config=FedVAR.Config(rank=1, weighting=weighting, step_size=0.5))
    ones = torch.ones(4, 2, dtype=torch.float64)
    result = strategy.aggregate(
        uplinks=[
            _uplink(gradient=ones, count=1),
            _uplink(gradient=0 * ones, count=3),
        ],
        global_params={"common": ones},
    )
    torch.testing.assert_close(result["common"], ones * (1 - 0.5 * expected))


def _experiment(*, directory: Path, **strategy: Any) -> Experiment:
    raw = directory / "raw"
    if not raw.exists():
        raw.mkdir()
        generator = torch.Generator().manual_seed(0)
        for client_id in range(3):
            step = torch.zeros(5)
            rows = ["DATE,TMP,DEW,WND_ANGLE,WND_RATE,SLP"]
            for index in range(480):
                # Rank-one dynamics for all, plus one coefficient of the client's own.
                step = (
                    0.15 * step.sum()
                    + torch.randn(5, generator=generator)
                    + (0.2 * step * (torch.arange(5) == client_id))
                )
                cells = ",".join(f"{value:.4f}" for value in step.tolist())
                rows.append(
                    f"2020-01-{index // 24 + 1:02}T{index % 24:02}:00:00,{cells}"
                )
            (raw / f"station{client_id}.csv").write_text("\n".join(rows))
    return Experiment.from_dict(
        values={
            "strategy": {"name": "FedVAR", "iterations": 4, **strategy},
            "data": {
                "source": {"name": "Weather5K", "raw_path": str(raw)},
                "split": {"input_length": 2, "output_length": 1},
                "store": {"root": str(directory / "prepared")},
            },
            "model": {"max_iterations": 50},
            "runtime": {"runs_dir": str(directory / "runs"), "device": "cpu"},
        }
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"rank": 1, "start": "zeros", "cap_step": False, "private": True},
        {"deviation_penalties": (0.01, 0.1, 1.0), "selection": "validation"},
        {"deviation_penalties": (0.01, 0.1, 1.0), "selection": "per_client"},
    ],
)
def test_a_run_learns_and_bills_the_gradients(tmp_path: Path, options: Any) -> None:
    rounds = run(experiment=_experiment(directory=tmp_path, **options)).rounds
    assert len(rounds) == 4
    # 10 x 5 float64 values and the sample count, from 3 clients.
    size = 3 * (10 * 5 * 8 + 4)
    assert rounds[1]["uplink_bytes"] == rounds[2]["uplink_bytes"] == size
    # The deviations stay with the clients.
    assert rounds[3]["uplink_bytes"] == 0
    if options.get("start") == "zeros":
        assert rounds[0]["uplink_bytes"] == size
    else:
        assert rounds[0]["uplink_bytes"] > size
        # Standardized data: a forecast of the mean scores about 1.
        assert rounds[3]["personalization_test_pooled_mse"] < 0.95


def test_settings_that_cannot_work_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sensitivity"):
        _experiment(directory=tmp_path, sensitivity=(1.0, 2.0))
    with pytest.raises(ValueError, match="join_ratio"):
        _experiment(directory=tmp_path, join_ratio=0.5)
