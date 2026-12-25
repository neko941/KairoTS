import json
import math
import sys
from pathlib import Path

import pytest
import torch
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.__main__ import main
from kairots.config.schema import Experiment
from kairots.registry import get
from kairots.runtime.orchestrator import run, same_runs


def test_a_completed_config_is_skipped_unless_forced(
    workspace_tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    experiment = ett_experiment(raw_path=raw, runs_dir=workspace_tmp_path / "runs")
    first = Path(run(experiment=experiment).run_dir)
    assert same_runs(experiment=experiment) == [(first, True)]
    config = workspace_tmp_path / "config.json"
    config.write_text(json.dumps(experiment.to_dict(), default=str), encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["kairots", "--config", str(config)])
    main()
    assert "already run in" in capsys.readouterr().err
    assert len(same_runs(experiment=experiment)) == 1

    monkeypatch.setattr(sys, "argv", ["kairots", "--config", str(config), "--force"])
    main()
    second = Path(json.loads(capsys.readouterr().out)["run_dir"])
    assert second.name.endswith("-2")
    assert second.name.split("-")[2] == first.name.split("-")[2]
    assert [path for path, _ in same_runs(experiment=experiment)] == sorted(
        [first, second]
    )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
@pytest.mark.parametrize(
    ("name", "precision"), [("DLinear", "fp32"), ("DLinear", "bf16"), ("OLS", "fp32")]
)
def test_multi_cuda_scatters_training_and_evaluation(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, precision: str
) -> None:
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA bfloat16 support")
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = ett_experiment(
        raw_path=raw,
        runs_dir=workspace_tmp_path / "runs",
        strategy="Centralized",
    ).to_dict()
    # One Serial worker splits each batch across the GPUs; more would switch to Ray.
    values["runtime"].update(device="multi_cuda", num_workers=1)
    values["model"] = {"name": name}
    values["learner"] = (
        {"name": "Estimator"} if name == "OLS" else {"precision": precision}
    )
    model_type = get(category="models", name=name)
    original = model_type.forward
    calls: list[tuple[bool, int, int | None, torch.dtype | None]] = []

    def record(model: torch.nn.Module, *, batch_x: torch.Tensor) -> torch.Tensor:
        if batch_x.is_cuda:
            calls.append(
                (
                    model.training,
                    len(batch_x),
                    batch_x.device.index,
                    torch.get_autocast_dtype("cuda")
                    if torch.is_autocast_enabled("cuda")
                    else None,
                )
            )
        return original(model, batch_x=batch_x)

    monkeypatch.setattr(model_type, "forward", record)
    result = run(experiment=Experiment.from_dict(values=values))
    test_mse = result.rounds[-1]["generalization_test_pooled_mse"]
    assert math.isfinite(test_mse)
    assert {0, 1} <= {gpu for training, _, gpu, _ in calls if not training}
    assert all(size <= 8 for _, size, _, _ in calls)
    training_calls = [(gpu, dtype) for training, _, gpu, dtype in calls if training]
    if name == "OLS":
        assert not training_calls
    else:
        assert {0, 1} <= {gpu for gpu, _ in training_calls}
        assert {dtype for _, dtype in training_calls} == {
            torch.bfloat16 if precision == "bf16" else None
        }

    values["runtime"]["device"] = "cuda"
    single = run(experiment=Experiment.from_dict(values=values))
    tolerance = 1e-3 if precision == "bf16" else 1e-5
    assert test_mse == pytest.approx(
        single.rounds[-1]["generalization_test_pooled_mse"], rel=tolerance
    )
