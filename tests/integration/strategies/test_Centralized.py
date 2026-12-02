from __future__ import annotations

import json
from pathlib import Path

import pytest
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.runtime.contracts import Message
from kairots.runtime.orchestrator import run
from kairots.strategies.Centralized import Centralized


def test_centralized_trains_one_model_on_pooled_data(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    result = run(
        experiment=ett_experiment(
            raw_path=raw,
            runs_dir=workspace_tmp_path / "runs",
            strategy="Centralized",
            iterations=1,
        )
    )
    selected = result.rounds[0]["selected_clients"]
    assert len(selected) == 1
    assert result.rounds[0]["communication_bytes"] == 0
    client_rows = [
        json.loads(line)
        for line in (Path(result.run_dir) / "clients.jsonl").read_text().splitlines()
    ]
    row = next(row for row in client_rows if row["client_id"] == selected[0])
    assert row["train_samples"] > 0
    strategy = Centralized(config=Centralized.Config())
    stub = Message(sender="server", receiver="server")
    with pytest.raises(ValueError):
        strategy.aggregate(uplinks=[stub, stub], global_params={})
