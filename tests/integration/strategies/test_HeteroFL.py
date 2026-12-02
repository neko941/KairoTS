from __future__ import annotations

from pathlib import Path

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_heterofl_bills_each_clients_submodel(workspace_tmp_path: Path) -> None:
    from integration.tasks.test_Classification import _config, _raw
    from kairots.registry import get
    from kairots.strategies.HeteroFL import HeteroFL
    from kairots.strategies.Submodel import _meta

    raw = _raw(root=workspace_tmp_path / "raw")
    values = _config(root=workspace_tmp_path, raw=raw, iterations=2)
    values["data"]["partition"] = {"name": "IID", "num_clients": 4, "seed": 0}
    values["model"] = {
        "name": "iTransformer",
        "head": "Classification",
        "d_model": 16,
        "d_ff": 32,
        "attention_heads": 4,
        "encoder_layers": 1,
    }
    values["strategy"] = {
        "name": "HeteroFL",
        "iterations": 2,
        "join_ratio": 1.0,
        "model_rates": [1.0, 0.5],
        "assignment": "fix",
    }
    experiment = Experiment.from_dict(values=values)
    result = run(experiment=experiment)
    model = get(category="models", name="iTransformer").Config(
        **{
            **values["model"],
            "input_length": 100,
            "input_channels": 6,
            "num_classes": 4,
        }
    )
    strategy = HeteroFL(config=experiment.strategy)

    def size(rate: float) -> int:
        config = strategy.submodel_config(config=model, rate=rate)
        return sum(4 * v.numel() for v in _meta(config=config).state_dict().values())

    # Clients 0-1 train the full model, clients 2-3 the half-width one; the
    # downlink adds each client's 4-byte rate.
    expected = 2 * size(1.0) + 2 * size(0.5)
    assert all(row["uplink_bytes"] == expected for row in result.rounds)
    assert all(row["downlink_bytes"] == expected + 16 for row in result.rounds)
    assert 0.0 <= result.rounds[-1]["generalization_test_pooled_accuracy"] <= 1.0
