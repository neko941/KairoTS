from __future__ import annotations

from pathlib import Path

import torch
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_timesnet_forecasting_completes(workspace_tmp_path: Path) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = ett_experiment(
        raw_path=raw,
        runs_dir=workspace_tmp_path / "runs",
        iterations=1,
    ).to_dict()
    values["model"] = {"name": "TimesNet"}
    result = run(experiment=Experiment.from_dict(values=values))
    assert result.rounds
    assert torch.isfinite(
        torch.tensor(result.rounds[-1]["generalization_test_pooled_mse"])
    )
