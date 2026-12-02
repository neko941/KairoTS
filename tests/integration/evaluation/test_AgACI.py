from __future__ import annotations

from pathlib import Path

from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_agaci_runs_a_one_step_scalar_stream(workspace_tmp_path: Path) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = ett_experiment(
        raw_path=raw,
        runs_dir=workspace_tmp_path / "runs",
        iterations=1,
    ).to_dict()
    values["data"]["source"].update(name="ETDataset", variant="ETTh1")
    values["data"]["source"]["input_channels"] = ["OT"]
    values["data"]["source"]["batch_size"] = 8
    values["data"]["split"]["output_length"] = 1
    values["model"] = {"name": "Linear"}
    values["task"] = {"name": "Forecasting"}
    values["evaluation"] = {
        "name": "AgACI",
        "loss": "MSE",
        "miscoverage": 0.1,
        "gamma_grid": [0.0, 0.01],
    }
    result = run(experiment=Experiment.from_dict(values=values))
    row = result.rounds[-1]
    assert row["generalization_test_pooled_agaci_steps"] > 0
    assert 0 <= row["generalization_test_pooled_agaci_coverage"] <= 1
    assert row["generalization_test_pooled_agaci_gamma_count"] == 2
