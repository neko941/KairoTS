"""Classes registered in a script run as `__main__` reach Ray workers."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from fixtures.synthetic import write_ett_sources

ROOT = Path(__file__).parents[2]


def test_script_classes_reach_ray_workers(workspace_tmp_path: Path) -> None:
    for name in ("single_file.py", "single_file.json"):
        shutil.copy(ROOT / "examples" / name, workspace_tmp_path)
    write_ett_sources(path=workspace_tmp_path / "raw")
    metrics = []
    for executor in ("Serial", "Ray"):
        subprocess.run(
            [
                sys.executable,
                "single_file.py",
                "--config",
                "single_file.json",
                "--data.source.raw_path",
                "raw",
                "--data.source.download",
                "false",
                "--data.split.input_length",
                "8",
                "--data.split.output_length",
                "3",
                "--strategy.iterations",
                "1",
                "--runtime.name",
                executor,
                "--runtime.num_workers",
                "2",
                "--runtime.runs_dir",
                f"runs-{executor}",
            ],
            cwd=workspace_tmp_path,
            env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            check=True,
            capture_output=True,
        )
        (path,) = workspace_tmp_path.glob(f"runs-{executor}/*/*/summary.json")
        summary = json.loads(path.read_text())
        assert summary["status"] == "completed"
        metrics.append(summary["final_metrics"]["generalization_test_pooled_mse"])
    assert abs(metrics[0] - metrics[1]) < 1e-4
