from __future__ import annotations

from pathlib import Path

import torch
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_local_only_keeps_private_models_and_bills_nothing(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    result = run(
        experiment=ett_experiment(
            raw_path=raw,
            runs_dir=workspace_tmp_path / "runs",
            strategy="LocalOnly",
            iterations=2,
            save_checkpoints=True,
        )
    )
    assert all(row["communication_bytes"] == 0 for row in result.rounds)
    assert all(row["selected_clients"] == [0, 1] for row in result.rounds)
    client_models = torch.load(
        Path(result.run_dir) / "checkpoints" / "final_clients.pt", weights_only=True
    )
    assert len(client_models) == 2
    assert any(
        not torch.equal(client_models[0][key], client_models[1][key])
        for key in client_models[0]
    )


def test_local_only_xgboost_estimator_completes(workspace_tmp_path: Path) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = ett_experiment(
        raw_path=raw,
        runs_dir=workspace_tmp_path / "runs",
        strategy="LocalOnly",
    ).to_dict()
    values["model"] = {"name": "XGBoost", "num_trees": 5, "max_depth": 2}
    values["learner"] = {"name": "Estimator"}
    result = run(experiment=Experiment.from_dict(values=values))
    assert result.rounds
    assert torch.isfinite(
        torch.tensor(result.rounds[-1]["generalization_test_pooled_mse"])
    )
