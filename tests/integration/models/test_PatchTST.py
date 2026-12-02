from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run

MODEL = {
    "name": "PatchTST",
    "patch_length": 4,
    "stride": 4,
    "padding_patch": "trim_start",
    "d_model": 8,
    "d_ff": 16,
    "attention_heads": 2,
    "encoder_layers": 1,
    "residual_attention": False,
    "activation": "relu",
    "dropout_before_head": True,
}
ENCODER = (
    "backbone.encoder_embedding.value.weight",
    "backbone.encoder_embedding.position",
    "backbone.encoder.0.attention.query.weight",
)


def _values(*, raw: Path, runs: Path, iterations: int) -> dict:
    values = ett_experiment(
        raw_path=raw,
        runs_dir=runs,
        strategy="Centralized",
        iterations=iterations,
        save_checkpoints=True,
    ).to_dict()
    values["data"]["split"]["input_length"] = 16
    values["model"] = dict(MODEL)
    values["scheduler"] = {"name": "OneCycle", "find_rate": True, "finder_steps": 5}
    return values


def _checkpoint(result: Any) -> dict[str, torch.Tensor]:
    return torch.load(Path(result.run_dir) / "checkpoints" / "final.pt")


def test_pretraining_then_linear_probing_then_fine_tuning(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = _values(raw=raw, runs=workspace_tmp_path / "pretrain", iterations=2)
    values["task"] = {"name": "MaskedPatches", "patch_length": 4, "stride": 4}
    values["evaluation"] = {
        "name": "Frozen",
        "loss": "MSE",
        "metrics": {"validation": ["MSE"], "test": ["MSE"]},
    }
    pretrained = run(experiment=Experiment.from_dict(values=values))
    encoder = _checkpoint(pretrained)
    assert "backbone.reconstruction.weight" in encoder

    values = _values(raw=raw, runs=workspace_tmp_path / "probe", iterations=2)
    values["strategy"]["frozen"] = [
        "backbone.encoder_embedding.*",
        "backbone.encoder.*",
    ]
    values["initialization"] = {"name": "Pretrained", "run_dir": pretrained.run_dir}
    probed = _checkpoint(run(experiment=Experiment.from_dict(values=values)))
    assert all(torch.equal(probed[key], encoder[key]) for key in ENCODER)

    values = _values(raw=raw, runs=workspace_tmp_path / "finetune", iterations=3)
    values["strategy"].update(
        frozen=["backbone.encoder_embedding.*", "backbone.encoder.*"],
        frozen_rounds=1,
    )
    values["scheduler"].update(cycle_lengths=[1, 2], cycle_scales=[1.0, 0.5])
    values["initialization"] = {"name": "Pretrained", "run_dir": pretrained.run_dir}
    tuned = _checkpoint(run(experiment=Experiment.from_dict(values=values)))
    assert not any(torch.equal(tuned[key], encoder[key]) for key in ENCODER)
