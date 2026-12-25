"""NeighborFL: neighbor bookkeeping, private buckets and complete streamed runs."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch

from kairots import Experiment, run
from kairots.data.sources.TelecomItalia import AREAS
from kairots.runtime.contracts import ClientState, Message, Result
from kairots.strategies.NeighborFL import ERRORS, TRIAL, NeighborFL, haversine_miles

# One mile of latitude, in degrees.
MILE = 1 / 69.093


def _strategy(**options: Any) -> NeighborFL:
    """Three clients on a line: 1 is 0.5 miles from 0, and 2 is 0.9 miles from 0."""
    strategy = NeighborFL(config=NeighborFL.Config(**options))
    strategy.places = [(9.0, 45.0), (9.0, 45 + 0.5 * MILE), (9.0, 45 - 0.9 * MILE)]
    return strategy


def _exchange(
    *, strategy: NeighborFL, current_iteration: int, errors: list[float]
) -> tuple[ClientState, list[Message]]:
    """One round in which client `n` trained to `10 ** n`; the others never see errors."""
    results = [
        Result(
            operation_id=(current_iteration, client_id, "fit"),
            uplink=Message(sender=f"client:{client_id}", receiver="server"),
            state=ClientState(
                model_state={"weight": torch.tensor([10.0**client_id])},
                extra={ERRORS: errors if client_id == 0 else [1.0, 1.0]},
            ),
            metrics={},
            train_samples=1,
        )
        for client_id in range(3)
    ]
    messages = strategy.exchange(results=results)
    return results[0].state, [
        message for message in messages if message.receiver == "client:0"
    ]


def test_a_neighbor_is_tested_kept_and_removed() -> None:
    strategy = _strategy(radius=1.0, removal="last", rising_rounds=1)
    state, messages = _exchange(strategy=strategy, current_iteration=0, errors=[5.0])
    # The nearest neighbor is tested first and does not change the client's own model.
    assert strategy.testing[0] == [1]
    assert state.model_state["weight"].item() == 1.0
    assert state.extra[TRIAL]["weight"].item() == pytest.approx((1 + 10) / 2)
    assert [message.sender for message in messages] == ["client:1"]

    state, messages = _exchange(
        strategy=strategy, current_iteration=1, errors=[4.0, 3.0]
    )
    assert strategy.favorites[0] == [1]
    assert strategy.reputation[0] == {1: 1.0}
    assert strategy.testing[0] == [2]
    assert state.model_state["weight"].item() == pytest.approx((1 + 10) / 2)
    assert state.extra[TRIAL]["weight"].item() == pytest.approx((1 + 10 + 100) / 3)
    assert [message.sender for message in messages] == ["client:1", "client:2"]

    # The error rises, so the favorite leaves after this round's average.
    state, _ = _exchange(strategy=strategy, current_iteration=2, errors=[6.0, 7.0])
    assert state.model_state["weight"].item() == pytest.approx((1 + 10) / 2)
    assert strategy.favorites[0] == []
    # Both wait for one round, so nothing is tested in round 3 or 4.
    assert strategy.testing[0] == [] and TRIAL not in state.extra
    _exchange(strategy=strategy, current_iteration=3, errors=[5.0])
    assert strategy.testing[0] == []
    _exchange(strategy=strategy, current_iteration=4, errors=[4.0])
    assert strategy.testing[0] == [1]


def test_the_code_spares_favorites_in_a_round_that_added_one() -> None:
    for reference, left in (("paper", []), ("code", [1])):
        strategy = _strategy(reference=reference)
        _exchange(strategy=strategy, current_iteration=0, errors=[1.0])
        _exchange(strategy=strategy, current_iteration=1, errors=[2.0, 1.5])
        assert strategy.favorites[0] == left


@pytest.mark.parametrize(
    ("removal", "removed"), [("last", 2), ("reputation", 1), ("random", None)]
)
def test_the_removal_rule_picks_the_favorite(removal: str, removed: int | None) -> None:
    strategy = _strategy(removal=removal, trigger="chance", removal_chance=1.0)
    strategy.meet(client_id=0, client_ids=[0, 1, 2])
    strategy.favorites[0] = [1, 2]
    strategy.reputation[0] = {1: 0.1, 2: 0.4}
    gone = strategy.remove(client_id=0, current_round=3, joined=False)
    assert len(gone) == 1
    assert removed is None or gone == [removed]
    assert strategy.last_try[0] == {gone[0]: 3}


def test_baselines_have_fixed_neighbors() -> None:
    for neighbors, radius, expected in (
        ("none", 1.0, 1.0),
        ("all", 1.0, 37.0),
        ("radius", 0.6, 5.5),
    ):
        strategy = _strategy(neighbors=neighbors, radius=radius)
        for index, error in enumerate((1.0, 2.0, 3.0)):
            state, _ = _exchange(
                strategy=strategy, current_iteration=index, errors=[error]
            )
            assert state.model_state["weight"].item() == pytest.approx(expected)
            assert state.extra == {}


def test_buckets_hide_the_distance_but_keep_the_radius() -> None:
    strategy = _strategy(radius=0.95, bucket_miles=(0.4, 0.92, 0.95))
    assert strategy.distance(client_id=0, peer=1) == 1.0
    assert strategy.distance(client_id=0, peer=2) == 1.0
    assert strategy.distance(client_id=1, peer=2) == math.inf
    with pytest.raises(ValueError, match="bucket_miles"):
        NeighborFL.Config(radius=2.0, bucket_miles=(0.5, 1.0))


def test_haversine_matches_a_known_distance() -> None:
    # Paris to London, about 213.5 miles.
    miles = haversine_miles(here=(2.3522, 48.8566), there=(-0.1278, 51.5074))
    assert miles == pytest.approx(213.5, abs=0.3)


def _values(*, directory: Path, **strategy: Any) -> dict[str, Any]:
    raw = directory / "raw"
    if not raw.exists():
        raw.mkdir()
        dates = pl.datetime_range(
            pl.datetime(2013, 11, 1), pl.datetime(2013, 11, 4), "10m", eager=True
        )
        noise = np.random.default_rng(0).normal(size=(4, len(dates)))
        steps = np.arange(len(dates))
        regions = {
            f"region {index}": 5 + np.sin(steps / 9 + index // 2) + 0.1 * noise[index]
            for index in range(4)
        }
        csv, geojson = AREAS["Milano"][1]
        pl.DataFrame({"": dates.dt.strftime("%Y-%m-%d %H:%M:%S"), **regions}).write_csv(
            raw / csv
        )
        features = [
            {
                "properties": {"NIL": name},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [9 + index / 200, 45],
                            [9.001 + index / 200, 45],
                            [9.001 + index / 200, 45.001],
                            [9 + index / 200, 45],
                        ]
                    ],
                },
            }
            for index, name in enumerate(regions)
        ]
        (raw / geojson).write_text(json.dumps({"features": features}), encoding="utf-8")
    return {
        "task": {"name": "Forecasting"},
        "data": {
            "source": {
                "name": "TelecomItalia",
                "raw_path": str(raw),
                "download": False,
                "batch_size": 16,
            },
            "split": {
                "name": "CompleteWindowRatio",
                "input_length": 12,
                "output_length": 1,
            },
            "store": {"root": str(directory / "prepared")},
        },
        "model": {"name": "LSTM", "hidden": 8, "dropout": 0.2, "layer_dropout": False},
        "learner": {
            "epochs": 1,
            "learning_rate": 0.01,
            "optimizer": {"name": "RMSprop"},
        },
        "strategy": {"name": "NeighborFL", "iterations": 12, **strategy},
        "training": {"name": "Stream", "skip": 60, "first": 12, "step": 12},
        "evaluation": {"interval": 12},
        "runtime": {"runs_dir": str(directory / "runs"), "device": "cpu"},
    }


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"pretrain_windows": 48, "removal": "reputation", "reference": "code"},
        {"neighbors": "all"},
        {"neighbors": "none", "error": "rmse"},
    ],
)
def test_a_run_bills_every_model_a_client_receives(
    tmp_path: Path, options: Any
) -> None:
    result = run(
        experiment=Experiment.from_dict(values=_values(directory=tmp_path, **options))
    )
    model = torch.nn.LSTM(1, 8, num_layers=2)
    size = 4 * (sum(value.numel() for value in model.state_dict().values()) + 9)
    fixed = {"all": 12, "none": 0}.get(options.get("neighbors", ""))
    sent = [row["communication_bytes"] / size for row in result.rounds]
    assert all(count == int(count) for count in sent)
    if fixed is not None:
        assert sent == [fixed] * 12
    else:
        # In round 0 every client receives one candidate's model.
        assert sent[0] == 4
    assert all(row["stream_mse"] > 0 for row in result.rounds)
    summary = json.loads((Path(result.run_dir) / "summary.json").read_text())
    assert summary["stream"]["stream_mse"] == pytest.approx(
        sum(row["stream_mse"] for row in result.rounds) / 12
    )


def test_pretraining_improves_the_first_forecasts(tmp_path: Path) -> None:
    first = []
    for windows in (0, 48):
        values = _values(
            directory=tmp_path, iterations=1, neighbors="none", pretrain_windows=windows
        )
        values["learner"]["epochs"] = 30
        values["evaluation"]["interval"] = 1
        first.append(run(experiment=Experiment.from_dict(values=values)).rounds[0])
    assert first[1]["stream_mse"] < 0.7 * first[0]["stream_mse"]


def test_settings_that_cannot_work_are_refused(tmp_path: Path) -> None:
    values = _values(directory=tmp_path, pretrain_windows=61)
    with pytest.raises(ValueError, match=r"training\.skip"):
        Experiment.from_dict(values=values)
    values = _values(directory=tmp_path)
    values["data"]["source"] = {"name": "ETDataset"}
    with pytest.raises(ValueError, match="location"):
        Experiment.from_dict(values=values)
