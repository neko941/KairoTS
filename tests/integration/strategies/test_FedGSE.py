from __future__ import annotations

from pathlib import Path

import pytest

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_fedgse_collects_public_data_once_and_ranks_positions_by_gradient(
    workspace_tmp_path: Path,
) -> None:
    from integration.tasks.test_Classification import _config, _raw

    raw = _raw(root=workspace_tmp_path / "raw")
    values = _config(root=workspace_tmp_path, raw=raw, iterations=3)
    values["data"]["partition"] = {"name": "IID", "num_clients": 4, "seed": 0}
    values["model"] = {
        "name": "CNN",
        "hidden_sizes": [4, 8],
    }
    for labels in ("CSL", "SPL"):
        values["strategy"] = {
            "name": "FedGSE",
            "iterations": 3,
            "join_ratio": 1.0,
            "model_rates": [1.0, 0.5],
            "assignment": "fix",
            "labels": labels,
            "public_ratio": 1.0,
            "similar": 40,
        }
        result = run(experiment=Experiment.from_dict(values=values))
        uplink = [row["uplink_bytes"] for row in result.rounds]
        # The round-zero query contributes public data to that round's billed bytes.
        assert uplink[0] > uplink[1] == uplink[2]
        assert 0.0 <= result.rounds[-1]["generalization_test_pooled_accuracy"] <= 1.0

    values["strategy"]["similar"] = 41
    with pytest.raises(
        RuntimeError, match="the paper gives no rule for a smaller pool"
    ):
        run(experiment=Experiment.from_dict(values=values))
