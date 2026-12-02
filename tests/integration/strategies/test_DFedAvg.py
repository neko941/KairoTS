from __future__ import annotations

from pathlib import Path

import torch
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.runtime.orchestrator import run


def test_dfedavg_gossips_models_without_server_traffic(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    result = run(
        experiment=ett_experiment(
            raw_path=raw,
            runs_dir=workspace_tmp_path / "runs",
            strategy="DFedAvg",
            iterations=2,
            save_checkpoints=True,
        )
    )
    assert all(row["peer_bytes"] > 0 for row in result.rounds)
    assert all(row["downlink_bytes"] == 0 for row in result.rounds)
    assert all(row["uplink_bytes"] == 0 for row in result.rounds)
    client_models = torch.load(
        Path(result.run_dir) / "checkpoints" / "final_clients.pt", weights_only=True
    )
    assert len(client_models) == 2
    assert all(
        torch.allclose(client_models[0][key], client_models[1][key])
        for key in client_models[0]
    )
