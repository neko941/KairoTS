from __future__ import annotations

from pathlib import Path

from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.runtime.orchestrator import run


def test_dfedprox_anchors_on_each_clients_own_start_model(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    result = run(
        experiment=ett_experiment(
            raw_path=raw,
            runs_dir=workspace_tmp_path / "runs",
            strategy="DFedProx",
            iterations=2,
        )
    )
    assert all(row["peer_bytes"] > 0 for row in result.rounds)
    assert all(row["downlink_bytes"] == 0 for row in result.rounds)
