"""HAS-FL transport, aggregation, and classification integration."""

from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
import torch

from kairots.config.schema import Experiment
from kairots.models.CNN import CNN
from kairots.runtime.contracts import Message
from kairots.runtime.orchestrator import run
from kairots.strategies.HASFL import HASFL


@pytest.mark.parametrize("reference", ["paper", "code"])
def test_weighted_prefix_updates_and_coverage(
    reference: Literal["paper", "code"],
) -> None:
    strategy = HASFL(
        config=HASFL.Config(reference=reference, gamma=0.01, warmup=0, beta=0.0)
    )
    model = CNN.Config(hidden_sizes=(4,))
    strategy.setup(
        experiment=SimpleNamespace(model=model, runtime=SimpleNamespace(seed=0))
    )
    strategy.caps = {0: 0.5, 1: 1.0}
    strategy.allocations = dict(strategy.caps)
    strategy.heterogeneity = dict.fromkeys(strategy.caps, 1.0)
    strategy.rates = dict(strategy.caps)
    global_params = dict(CNN(config=model).state_dict())
    name = "blocks.0.convolution.weight"
    uplinks = []
    for client, sample_count, delta in ((0, 1, 1.0), (1, 3, 4.0)):
        downlink = strategy.build_downlink(
            global_params=global_params, client_id=client
        )
        uplinks.append(
            Message(
                sender=f"client:{client}",
                receiver="server",
                tensors={
                    key: torch.full_like(value, delta if key == name else 0)
                    for key, value in downlink.tensors.items()
                    if value.is_floating_point()
                },
                scalars={"train_samples": sample_count},
            )
        )
    assert uplinks[0].billed_bytes < uplinks[1].billed_bytes
    assert uplinks[0].tensors["classifier.weight"].shape[0] == model.num_classes
    merged = strategy.aggregate(uplinks=uplinks, global_params=global_params)
    assert (merged[name] - global_params[name])[:, 0, 0, 0].tolist() == pytest.approx(
        [3.25, 3.25, 4.0, 4.0]
    )
    assert strategy.heterogeneity[0] == pytest.approx((1 - 3.25) ** 2 / 3.25**2)
    assert (strategy.allocations[1] == 1.0) is (reference == "paper")


def test_hasfl_runs_classification_rounds(workspace_tmp_path: Path) -> None:
    from integration.tasks.test_Classification import _config, _raw

    raw = _raw(root=workspace_tmp_path / "raw")
    values = _config(root=workspace_tmp_path, raw=raw, iterations=2)
    values["data"]["partition"] = {"name": "IID", "num_clients": 4, "seed": 0}
    values["model"] = {"name": "CNN", "hidden_sizes": [4, 8]}
    values["learner"]["optimizer"] = {"name": "SGD"}
    values["strategy"] = {
        "name": "HASFL",
        "iterations": 2,
        "warmup": 0,
        "adapt_interval": 1,
        "norm_interval": 1,
    }
    result = run(experiment=Experiment.from_dict(values=values))
    assert len(result.rounds) == 2
    assert all(row["uplink_bytes"] > 0 for row in result.rounds)
