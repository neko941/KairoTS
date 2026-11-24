import math
from pathlib import Path

from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_emixup_runs_with_task_preparation_and_weighted_losses(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = ett_experiment(
        raw_path=raw,
        runs_dir=workspace_tmp_path / "runs",
        iterations=1,
        save_checkpoints=False,
    ).to_dict()
    values["data"]["augmentation"] = {"name": "EMixup", "vertical_flip_rate": 1.0}
    values["model"] = {"name": "DLinear"}
    values["strategy"] = {"name": "LocalOnly", "iterations": 1}
    result = run(experiment=Experiment.from_dict(values=values))

    assert math.isfinite(result.rounds[0]["generalization_test_pooled_mse"])
