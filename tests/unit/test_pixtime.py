from typing import Any

import pytest
import torch

from kairots.data.partitions.DealtWindows import DealtWindows
from kairots.models.PiXTime import SHARED, PiXTime
from kairots.runtime.contracts import Message
from kairots.strategies.PiXTime import PiXTime as Strategy

SMALL: dict[str, Any] = {
    "d_model": 16,
    "d_ff": 32,
    "decoder_feedforward": 32,
    "attention_heads": 2,
}


def test_table1_parameter_counts() -> None:
    # Paper Table 1: 36 variables, look-back 720, patch 24, horizon 120.
    model = PiXTime(
        config=PiXTime.Config(
            input_length=720,
            output_length=120,
            input_channels=36,
            output_channels=36,
            patch_length=24,
        )
    )
    total = sum(p.numel() for p in model.parameters())
    shared = sum(p.numel() for n, p in model.named_parameters() if n.startswith(SHARED))
    assert round(total / 1e6, 2) == 10.06
    assert round(shared / 1e6, 2) == 7.82


@pytest.mark.parametrize(
    ("fields", "channels", "length", "outputs"),
    [
        ({}, 7, 96, 7),  # M2M
        ({"output_channels": 1}, 7, 192, 1),  # M2U: input holds the horizon rows too
        ({"input_channels": 1, "output_channels": 1}, 1, 96, 1),  # U2U
        ({"abstract_token": False}, 7, 96, 7),
        ({"head_tokens": "all"}, 7, 96, 7),
        ({"variable_embedding": "static"}, 7, 96, 7),
        ({"variable_embedding": "none"}, 7, 96, 7),
    ],
)
def test_forms_and_ablations_forecast_the_targets(
    fields: dict[str, Any], channels: int, length: int, outputs: int
) -> None:
    model = PiXTime(config=PiXTime.Config(**{**SMALL, **fields}))
    assert model(batch_x=torch.randn(2, length, channels)).shape == (2, 96, outputs)


def test_unknown_category_gets_a_local_embedding() -> None:
    config = PiXTime.Config(
        **SMALL,
        input_channels=4,
        output_channels=1,
        channel_names=("OT", "a", "b", "z"),
        categories=("b", "a"),
    )
    model = PiXTime(config=config)
    assert model.rows.tolist() == [1, 0, 900]
    assert model.temporary is not None and model.temporary.shape == (1, 16)
    assert "temporary" in model.state_dict() and model(
        batch_x=torch.randn(2, 192, 4)
    ).shape == (2, 96, 1)


def test_m2u_forecast_reads_the_auxiliaries() -> None:
    torch.manual_seed(0)
    model = PiXTime(config=PiXTime.Config(**SMALL, output_channels=1, dropout=0.0))
    model.eval()
    batch = torch.randn(1, 192, 7)
    changed = batch.clone()
    changed[:, :96, 3] = torch.randn(96)  # a shift alone is normalized away
    assert not torch.allclose(model(batch_x=batch), model(batch_x=changed))


@pytest.mark.parametrize("deal", ["iid", "dirichlet"])
def test_dealt_windows_cover_the_train_windows_once(deal: Any) -> None:
    partition = DealtWindows(config=DealtWindows.Config(num_clients=8, deal=deal))
    windows = list(range(1000))
    shares = [partition.deal(windows=windows, client_id=c) for c in range(8)]
    assert sorted(w for share in shares for w in share) == windows
    assert all(share == sorted(share) and len(share) >= 10 for share in shares)


def test_strategy_averages_only_the_shared_modules() -> None:
    strategy = Strategy(config=Strategy.Config())
    global_params = {"shared.w": torch.zeros(2), "head.w": torch.ones(2)}
    assert strategy.build_downlink(
        global_params=global_params, client_id=0
    ).tensors.keys() == {"shared.w"}
    uplink, kept = strategy.split_state(parameters=global_params)
    assert uplink.keys() == {"shared.w"} and kept.keys() == {"head.w"}
    uplinks = [
        Message(
            sender="c", receiver="server", tensors={"shared.w": torch.full((2,), v)}
        )
        for v in (1.0, 3.0)
    ]
    merged = strategy.aggregate(uplinks=uplinks, global_params=global_params)
    assert merged["shared.w"].tolist() == [2.0, 2.0]
    assert merged["head.w"].tolist() == [1.0, 1.0]


def test_normalization_makes_the_forecast_follow_scale_and_shift() -> None:
    torch.manual_seed(0)
    model = PiXTime(config=PiXTime.Config(**SMALL, dropout=0.0))
    model.eval()
    batch = torch.randn(2, 96, 7)
    with torch.no_grad():
        moved = model(batch_x=3.0 * batch + 5.0)
        assert torch.allclose(moved, 3.0 * model(batch_x=batch) + 5.0, atol=1e-4)


def test_table2_config_trains_ten_epochs_halving_the_rate() -> None:
    from kairots.__main__ import experiments

    runs = experiments(
        path="configs/reproduce/PiXTime/Table2-PiXTime-ETTh1.json", arguments=[]
    )
    assert [label for label, _ in runs] == ["96", "192", "336", "720"]
    _, experiment = runs[2]
    assert (
        experiment.strategy.name == "Centralized"
        and experiment.strategy.iterations == 10
    )
    assert experiment.scheduler.factor == 0.5 and experiment.evaluation.interval == 10
    assert (experiment.model.d_model, experiment.model.d_ff) == (256, 1024)
