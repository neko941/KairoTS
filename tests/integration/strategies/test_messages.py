from __future__ import annotations

import json
from pathlib import Path

from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_messages_bill_only_what_crosses_the_network(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)

    def traffic(*, strategy: str) -> tuple[int, int, int]:
        # SGD for every strategy, as SCAFFOLD requires; optimizer state is not billed.
        values = ett_experiment(
            raw_path=raw,
            runs_dir=workspace_tmp_path / "runs",
            strategy=strategy,
            optimizer="SGD",
        ).to_dict()
        result = run(experiment=Experiment.from_dict(values=values))
        row = result.rounds[0]
        client_rows = [
            json.loads(line)
            for line in (Path(result.run_dir) / "clients.jsonl")
            .read_text()
            .splitlines()
            if json.loads(line)["current_iter"] == row["current_iter"]
        ]
        # Every billed byte of this setting is attributed to one client.
        for kind in ("downlink_bytes", "uplink_bytes", "peer_bytes"):
            assert sum(client_row[kind] for client_row in client_rows) == row[kind]
        return row["downlink_bytes"], row["uplink_bytes"], len(row["selected_clients"])

    downlink, uplink, clients = traffic(strategy="FedAvg")
    # Sample-weighted averaging: the model plus a 4-byte sample count per client.
    assert uplink == downlink + 4 * clients and downlink > 0
    # Personal models stay on the client; APFL and SCAFFOLD average unweighted, and
    # control variates double both directions.
    assert traffic(strategy="Ditto") == (downlink, uplink, clients)
    assert traffic(strategy="APFL") == (downlink, downlink, clients)
    assert traffic(strategy="SCAFFOLD") == (2 * downlink, 2 * downlink, clients)
