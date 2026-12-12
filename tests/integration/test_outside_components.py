"""The examples run as a user would run them, with KairoTS as a dependency only."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from fixtures.synthetic import write_ett_sources

ROOT = Path(__file__).parents[2]
EXAMPLES = ROOT / "examples"
# Small enough for the synthetic ETT files; every other setting is the example's.
SMALL = [
    "--data.source.raw_path",
    "raw",
    "--data.source.download",
    "false",
    "--data.split.input_length",
    "8",
    "--data.split.output_length",
    "3",
    "--strategy.iterations",
    "2",
]


def _run(*, arguments: list[str], cwd: Path, path: str = "") -> str:
    done = subprocess.run(
        [sys.executable, *arguments],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([path, str(ROOT / "tests")])},
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout


def _completed(*, cwd: Path) -> list[dict]:
    summaries = sorted(cwd.glob("runs/*/*/summary.json"))
    assert summaries
    loaded = [json.loads(path.read_text()) for path in summaries]
    assert all(summary["status"] == "completed" for summary in loaded)
    return loaded


def test_two_files_example_runs(workspace_tmp_path: Path) -> None:
    for name in ("components.py", "run.py"):
        shutil.copy(EXAMPLES / "two_files" / name, workspace_tmp_path)
    _run(arguments=["run.py"], cwd=workspace_tmp_path)
    (summary,) = _completed(cwd=workspace_tmp_path)
    assert summary["final_metrics"]["current_iter"] == 2


def test_single_file_example_runs_through_the_cli(workspace_tmp_path: Path) -> None:
    for name in ("single_file.py", "single_file.json"):
        shutil.copy(EXAMPLES / name, workspace_tmp_path)
    write_ett_sources(path=workspace_tmp_path / "raw")
    _run(
        arguments=["single_file.py", "--config", "single_file.json", *SMALL],
        cwd=workspace_tmp_path,
    )
    _completed(cwd=workspace_tmp_path)


def test_package_example_is_found_through_its_entry_points(
    workspace_tmp_path: Path,
) -> None:
    # What `pip install examples/package` puts on sys.path, without a build.
    site = workspace_tmp_path / "site"
    shutil.copytree(EXAMPLES / "package" / "src", site)
    project = tomllib.loads((EXAMPLES / "package" / "pyproject.toml").read_text())
    info = site / "kairots_example-0.1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: kairots-example\nVersion: 0.1.0\n"
    )
    (info / "entry_points.txt").write_text(
        "".join(
            f"[{group}]\n"
            + "".join(f"{name} = {value}\n" for name, value in entries.items())
            for group, entries in project["project"]["entry-points"].items()
        )
    )
    shutil.copy(EXAMPLES / "package" / "config.json", workspace_tmp_path)
    write_ett_sources(path=workspace_tmp_path / "raw")
    listed = _run(
        arguments=["-m", "kairots", "list", "models"],
        cwd=workspace_tmp_path,
        path=str(site),
    )
    assert "ResidualMLP" in listed
    _run(
        arguments=["-m", "kairots", "--config", "config.json", *SMALL],
        cwd=workspace_tmp_path,
        path=str(site),
    )
    _completed(cwd=workspace_tmp_path)
