from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_autoencoder_is_trained_then_loaded_and_kept_frozen(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)

    def train(
        *, stage: str, input_length: int, iterations: int, **changes: Any
    ) -> tuple[Any, dict[str, torch.Tensor]]:
        values = ett_experiment(
            raw_path=raw,
            runs_dir=workspace_tmp_path / f"{stage}-{iterations}",
            strategy="Centralized",
            iterations=iterations,
            save_checkpoints=True,
        ).to_dict()
        values["data"]["split"]["input_length"] = input_length
        values["model"] = {
            "name": "LatentTSF",
            "stage": stage,
            "d_model": 8,
            "d_ff": 16,
        }
        result = run(experiment=Experiment.from_dict(values=values | changes))
        state = torch.load(Path(result.run_dir) / "checkpoints" / "final.pt")
        return result, {
            name: value
            for name, value in state.items()
            if name.startswith("autoencoder.")
        }

    reconstruction = {
        "task": {"name": "Reconstruction"},
        "evaluation": {
            "name": "Frozen",
            "loss": "MAE",
            "metrics": {"validation": ["MAE"], "test": ["MAE"]},
        },
    }
    _, early = train(
        stage="autoencoder", input_length=8, iterations=1, **reconstruction
    )
    source, trained = train(
        stage="autoencoder", input_length=8, iterations=3, **reconstruction
    )
    assert all(not torch.equal(trained[name], early[name]) for name in trained)

    _, loaded = train(
        stage="forecasting",
        input_length=16,
        iterations=2,
        initialization={"name": "Pretrained", "run_dir": source.run_dir},
        evaluation={
            "name": "Frozen",
            "loss": "PredictionAlignment",
            "metrics": {"validation": ["MSE"], "test": ["MSE"]},
        },
    )
    assert all(torch.equal(loaded[name], trained[name]) for name in trained)
