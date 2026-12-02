from __future__ import annotations

from pathlib import Path

import pytest
import torch
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_fedpaq_bills_the_quantized_uplink(workspace_tmp_path: Path) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    result = run(
        experiment=ett_experiment(
            raw_path=raw,
            runs_dir=workspace_tmp_path / "runs",
            strategy="FedPAQ",
            iterations=2,
            optimizer="SGD",
        )
    )
    # Default 8 levels: a sign bit and 4 magnitude bits per value plus a 32-bit
    # norm, per client.
    for row in result.rounds:
        values_per_client = row["downlink_bytes"] // 4 // 2
        assert row["uplink_bytes"] == 2 * -(-(values_per_client * 5 + 32) // 8)


def test_fedpaq_rejects_non_sgd_and_optimizer_state(workspace_tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="learner.optimizer.name"):
        ett_experiment(
            raw_path=workspace_tmp_path / "raw",
            runs_dir=workspace_tmp_path / "runs",
            strategy="FedPAQ",
            optimizer="Adam",
        )

    values = ett_experiment(
        raw_path=workspace_tmp_path / "raw",
        runs_dir=workspace_tmp_path / "runs",
        strategy="FedPAQ",
        optimizer="SGD",
    ).to_dict()
    values["learner"]["optimizer"]["momentum"] = 0.9
    with pytest.raises(ValueError, match="zero momentum"):
        Experiment.from_dict(values=values)


def test_fedpaq_runs_tau_local_sgd_steps_per_period(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Algorithm 1: each sampled node runs local_steps SGD steps from x_k between
    # averagings, drawing mini-batches with replacement.
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = ett_experiment(
        raw_path=raw,
        runs_dir=workspace_tmp_path / "runs",
        strategy="FedPAQ",
        iterations=2,
        optimizer="SGD",
    ).to_dict()
    values["learner"]["epochs"] = 2
    values["learner"]["batches_per_epoch"] = 1
    values["strategy"]["local_steps"] = 10
    values["strategy"]["participants"] = 1
    steps: list[int] = []
    original = torch.optim.SGD.step

    def counted(self: torch.optim.SGD, *args: object, **kwargs: object) -> object:
        steps.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.SGD, "step", counted)
    result = run(experiment=Experiment.from_dict(values=values))
    # Explicit local_steps overrides legacy epochs/batches_per_epoch settings.
    # Exactly one of the two available clients participates each round.
    assert all(len(row["selected_clients"]) == 1 for row in result.rounds)
    assert len(steps) == 2 * 1 * 10
    # Only the sampled client uploads; the uplink is quantized.
    for row in result.rounds:
        values_per_client = row["downlink_bytes"] // 4
        assert row["uplink_bytes"] == -(-(values_per_client * 5 + 32) // 8)
