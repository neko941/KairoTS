"""FedDA: profiles, clustering, attention steps and a short run."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch

from kairots import Experiment, run
from kairots.data.sources.TelecomItalia import AREAS, TelecomItalia, centroid
from kairots.models.PeriodicLSTM import PeriodicLSTM
from kairots.runtime.contracts import Message
from kairots.strategies.FedDA import FedDA, kmeans


def test_a_profile_is_the_mean_day_of_each_calendar_week() -> None:
    # Two steps a day; the first week has one day, the second seven, the third one.
    values = torch.arange(18.0)[:, None]
    strategy = FedDA(config=FedDA.Config(profile_day_steps=2, first_week_days=1))
    days = values.view(9, 2).double()
    expected = torch.cat([days[0], days[1:8].mean(0), days[8]])
    expected = (expected - expected.mean()) / expected.std()
    torch.testing.assert_close(strategy.profile(values=values)[:, 0], expected.float())


def test_kmeans_fills_empty_clusters_with_far_points() -> None:
    points = torch.tensor([[0.0], [0.1], [5.0], [5.1], [20.0]], dtype=torch.float64)
    labels = kmeans(points=points, centers=torch.zeros(3, 1, dtype=torch.float64))
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert len(labels.unique()) == 3


@pytest.mark.parametrize("reference", ["paper", "code"])
def test_one_attention_step_follows_the_equations(reference: str) -> None:
    generator = torch.Generator().manual_seed(0)

    def model() -> dict[str, torch.Tensor]:
        return {
            "weight": torch.randn(3, 2, generator=generator),
            "bias": torch.randn(3, generator=generator),
        }

    strategy = FedDA(config=FedDA.Config(reference=reference, rho=-0.3, step_size=0.7))
    strategy.quasi, current, received = model(), model(), [model() for _ in range(3)]
    result = strategy.attend(current=current, received=received)
    power = 2 if reference == "paper" else 1
    names = list(current)
    pull = [
        np.exp(np.linalg.norm(current[key] - strategy.quasi[key]) ** power)
        for key in names
    ]
    for key, weight in zip(names, pull, strict=True):
        score = np.array(
            [
                np.exp(np.linalg.norm(current[key] - item[key]) ** power)
                for item in received
            ]
        )
        step = sum(
            share * (current[key] - item[key])
            for share, item in zip(score / score.sum(), received, strict=True)
        )
        step = step - 0.3 * weight / sum(pull) * (current[key] - strategy.quasi[key])
        torch.testing.assert_close(
            result[key], current[key] - 0.7 * step, rtol=1e-4, atol=1e-5
        )


def test_cluster_models_persist_only_in_the_paper() -> None:
    for reference, kept in (("paper", True), ("code", False)):
        strategy = FedDA(config=FedDA.Config(reference=reference, rho=0.0))
        strategy.quasi = {"weight": torch.zeros(2)}
        strategy.labels = {0: 0, 1: 1}
        message = Message(
            sender="client:1", receiver="server", tensors={"weight": torch.ones(2)}
        )
        result = strategy.aggregate(
            uplinks=[message], global_params={"weight": torch.full((2,), 9.0)}
        )
        # The first round starts at the quasi-global model, not at the given one.
        torch.testing.assert_close(result["weight"], torch.ones(2))
        assert bool(strategy.cluster_models) is kept


def test_the_period_branch_reads_the_same_hour_of_earlier_days() -> None:
    model = PeriodicLSTM(
        config=PeriodicLSTM.Config(input_length=10, closeness=2, days=2, day_steps=4)
    ).eval()
    assert model.period is not None
    batch_x = torch.randn(3, 10, 1)
    expected = model.projection(
        model.closeness(batch_x[:, [9, 8]])[0][:, -1]
        + model.period(batch_x[:, [6, 2]])[0][:, -1]
    )
    torch.testing.assert_close(model(batch_x=batch_x)[:, 0], expected)
    with pytest.raises(ValueError, match="input_length"):
        PeriodicLSTM.Config(input_length=7, days=2, day_steps=4)


def _raw(*, root: Path) -> None:
    dates = pl.datetime_range(
        pl.datetime(2013, 11, 1), pl.datetime(2013, 12, 12, 23, 50), "10m", eager=True
    )
    hours = np.arange(len(dates)) / 6
    regions = {
        f"region {index}": 5 + np.sin(hours * np.pi / 12 + index // 3)
        for index in range(6)
    }
    csv, geojson = AREAS["Milano"][1]
    pl.DataFrame({"": dates.dt.strftime("%Y-%m-%d %H:%M:%S"), **regions}).write_csv(
        root / csv
    )
    features = [
        {
            "properties": {"NIL": name},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [9 + index, 45],
                        [10 + index, 45],
                        [10 + index, 46],
                        [9 + index, 45],
                    ]
                ],
            },
        }
        # The map lists the regions in another order than the traffic file.
        for index, name in reversed(list(enumerate(regions)))
    ]
    (root / geojson).write_text(json.dumps({"features": features}), encoding="utf-8")


def test_locations_follow_the_client_order(tmp_path: Path) -> None:
    _raw(root=tmp_path)
    config = TelecomItalia.Config(raw_path=str(tmp_path), hourly=True)
    source = TelecomItalia.load(config=config)
    assert list(TelecomItalia.locations(config=config)) == [
        name for name, _ in source.clients
    ]
    assert source.clients[0][1].height == 42 * 24
    square = [[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]
    small = [[9, 9], [9.1, 9], [9.1, 9.1], [9, 9]]
    assert centroid(
        geometry={"type": "MultiPolygon", "coordinates": [[small], [square]]}
    ) == pytest.approx((1.0, 1.0))


def _values(*, tmp_path: Path, **strategy: Any) -> dict[str, Any]:
    return {
        "task": {"name": "Forecasting"},
        "data": {
            "source": {
                "name": "TelecomItalia",
                "raw_path": str(tmp_path),
                "download": False,
                "hourly": True,
                "batch_size": 64,
            },
            "split": {
                "name": "CompleteWindowRatio",
                "input_length": 72,
                "output_length": 1,
            },
        },
        "model": {"name": "PeriodicLSTM", "hidden": 4},
        "learner": {"epochs": 1, "learning_rate": 0.01, "optimizer": {"name": "SGD"}},
        "strategy": {
            "name": "FedDA",
            "iterations": 2,
            "clusters": 2,
            "quasi_epochs": 2,
            **strategy,
        },
        "runtime": {"runs_dir": str(tmp_path / "runs"), "device": "cpu"},
    }


def test_a_run_bills_the_profiles_once(tmp_path: Path) -> None:
    _raw(root=tmp_path)
    experiment = Experiment.from_dict(values=_values(tmp_path=tmp_path))
    first, second = run(experiment=experiment).rounds
    extra = first["uplink_bytes"] - second["uplink_bytes"]
    # Six float32 profiles of whole weeks times 24 hours.
    assert extra > 0
    assert extra % (6 * 24 * 4) == 0


def test_a_source_without_locations_needs_one_cluster(tmp_path: Path) -> None:
    values = _values(tmp_path=tmp_path)
    values["data"]["source"] = {"name": "ETDataset"}
    with pytest.raises(ValueError, match="location"):
        Experiment.from_dict(values=values)
