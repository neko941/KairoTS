from __future__ import annotations

from pathlib import Path

from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_fedpmt_uploads_only_trained_groups(workspace_tmp_path: Path) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = ett_experiment(
        raw_path=raw,
        runs_dir=workspace_tmp_path / "runs",
        strategy="FedPMT",
        iterations=2,
    ).to_dict()
    values["model"] = {"name": "DLinear"}
    result = run(experiment=Experiment.from_dict(values=values))
    # DLinear has two equal groups (seasonal, trend): client 0 uploads the trend
    # only, client 1 both, so the uplink is three quarters of the downlink.
    assert all(
        row["uplink_bytes"] * 4 == row["downlink_bytes"] * 3 for row in result.rounds
    )
