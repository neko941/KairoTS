"""The point forecast measures of Hewamalage et al., each against its formula written out in NumPy."""

from collections.abc import Callable

import numpy as np
import pytest
import torch

from kairots.evaluation.base import metric_config
from kairots.metrics._history import history
from kairots.registry import get

SEASON = 3
HORIZON = 4
OFFSET = 1
ORIGINS = (12, 13, 17)
NEEDS = {
    "seasonal_scale",
    "seasonal_squared_scale",
    "history_mean",
    "running_mean",
    "benchmark",
}


def _client(*, seed: int, channels: int) -> dict[str, np.ndarray]:
    """A client's windows and context, computed with plain loops."""
    generator = np.random.default_rng(seed)
    series = generator.uniform(1, 9, (30, channels))
    data = {
        name: np.empty((len(ORIGINS), HORIZON, channels))
        for name in ("y", "naive", "mean", "running", "scale", "squared")
    }
    for i, origin in enumerate(ORIGINS):
        start = origin + OFFSET
        for c in range(channels):
            steps = [series[t, c] - series[t - SEASON, c] for t in range(SEASON, start)]
            for h in range(HORIZON):
                row = start + h
                source = row
                while source >= origin:
                    source -= SEASON
                data["y"][i, h, c] = series[row, c]
                data["naive"][i, h, c] = series[source, c]
                data["mean"][i, h, c] = np.mean(series[:start, c])
                data["running"][i, h, c] = np.mean(series[: row + 1, c])
                data["scale"][i, h, c] = np.mean(np.abs(steps))
                data["squared"][i, h, c] = np.mean(np.square(steps))
    data["p"] = data["y"] + generator.normal(0, 1, data["y"].shape)
    data["y"][0, 1, 0] = np.nan
    data["series"] = series
    return data


CLIENTS = [_client(seed=0, channels=2), _client(seed=1, channels=1)]


def _pool(key: str) -> np.ndarray:  # positional: a one-letter lookup in formulas.
    """Every scored position of both clients."""
    return np.concatenate([d[key][np.isfinite(d["y"])] for d in CLIENTS])


def _each() -> list[dict[str, np.ndarray]]:
    """The scored positions of each of the three series."""
    keys = ("y", "p", "naive")
    return [
        {key: d[key][..., c][np.isfinite(d["y"][..., c])] for key in keys}
        for d in CLIENTS
        for c in range(d["y"].shape[2])
    ]


def _per_series(
    formula: Callable[..., float],
) -> float:  # positional: wraps one lambda per measure.
    return float(np.mean([formula(s["y"], s["p"], s["naive"]) for s in _each()]))


def _expected() -> dict[str, float]:
    y, p, b = _pool("y"), _pool("p"), _pool("naive")
    e = y - p
    pct, size, rel = 100 * e / y, np.abs(y) + np.abs(p), np.abs(e / (y - b))
    logs = np.log(y + 1) - np.log(p + 1)
    scaled = np.abs(e) / _pool("scale")
    rate = p - _pool("running")
    ratios = [
        (
            len(s["y"]),
            np.abs(s["y"] - s["p"]).mean() / np.abs(s["y"] - s["naive"]).mean(),
        )
        for s in _each()
    ]
    total = sum(length for length, _ in ratios)
    root = lambda values: float(np.sqrt(np.mean(values)))  # noqa: E731
    geometric = lambda values: float(np.prod(values) ** (1 / len(values)))  # noqa: E731
    return {
        "ME": e.mean(),
        "RMSE": root(e**2),
        "RMdSE": np.sqrt(np.median(e**2)),
        "MdAE": np.median(np.abs(e)),
        "GMAE": geometric(np.abs(e)),
        "WMAE": np.abs(e).mean(),
        "MdAPE": np.median(np.abs(pct)),
        "RMSPE": root(pct**2),
        "RMdSPE": np.sqrt(np.median(pct**2)),
        "SMdAPE": np.median(200 * np.abs(e) / size),
        "MSMAPE": np.mean(200 * np.abs(e) / np.maximum(size + 0.1, 0.6)),
        "MAAPE": np.arctan(np.abs(e / y)).mean(),
        "WAPE": _per_series(lambda t, f, _: np.abs(t - f).sum() / np.abs(t).sum()),
        "SWAPE": _per_series(
            lambda t, f, _: np.abs(t - f).sum() / (np.abs(t) + np.abs(f)).sum()
        ),
        "WRMSPE": _per_series(
            lambda t, f, _: np.sqrt(((t - f) ** 2).sum() / np.abs(t).sum())
        ),
        "RTAE": _per_series(lambda t, f, _: np.abs(t - f).mean() / np.abs(t).mean()),
        "SME": (e / _pool("mean")).mean(),
        "SMSE": ((e / _pool("mean")) ** 2).mean(),
        "SMAE": (np.abs(e) / _pool("mean")).mean(),
        "ND": np.abs(e).sum() / np.abs(y).sum(),
        "NRMSE": root(e**2) / np.abs(y).mean(),
        "MRAE": rel.mean(),
        "MdRAE": np.median(rel),
        "RMRSE": root(rel**2),
        "GMRAE": geometric(rel),
        "RelMAE": np.abs(e).mean() / np.abs(y - b).mean(),
        "RelMSE": (e**2).mean() / ((y - b) ** 2).mean(),
        "RelRMSE": root(e**2) / root((y - b) ** 2),
        "RSE": np.sqrt((e**2).sum() / ((y - y.mean()) ** 2).sum()),
        "AvgRelMAE": np.prod([ratio**length for length, ratio in ratios])
        ** (1 / total),
        "MdASE": np.median(scaled),
        "RMSSE": root(e**2 / _pool("squared")),
        "PercentageBetter": 100 * np.mean(np.abs(e) < np.abs(y - b)),
        "CriticalEvents": 100 * np.mean(np.abs(e) > 0),
        "RMSLE": root(logs**2),
        "NWRMSLE": root(logs**2),
        "MSR": (rate**2).sum(),
        "MAR": np.abs(rate).sum(),
        "CORR": _per_series(lambda t, f, _: np.corrcoef(t, f)[0, 1]),
    }


def _score(*, name: str, **options: object) -> float:
    """Score each client in two batches, then merge the clients."""
    metric_type = get(category="metrics", name=name)
    build = lambda: metric_type(  # noqa: E731
        config=metric_config(
            metric_type=metric_type, name=name, options={name: options}
        )
    )
    pooled = build()
    for data in CLIENTS:
        past = history(
            names=NEEDS & set(metric_type.NEEDS),
            series=torch.tensor(data["series"]),
            target_rows=[origin + OFFSET for origin in ORIGINS],
            output_length=HORIZON,
            offset_length=OFFSET,
            seasonality=SEASON,
        )
        metric = build()
        for part in (slice(0, 2), slice(2, 3)):
            metric.update(
                prediction=torch.tensor(data["p"][part]),
                target=torch.tensor(data["y"][part]),
                **{key: value[part] for key, value in past.items()},
            )
        pooled.merge(other=metric)
    return pooled.compute()


@pytest.mark.parametrize(("name", "expected"), _expected().items())
def test_measure_equals_its_formula(name: str, expected: float) -> None:
    assert _score(name=name) == pytest.approx(expected, rel=1e-9)
    with pytest.raises(ValueError, match="no observations"):
        get(category="metrics", name=name)(config=None).compute()


def test_weights_margins_and_windows_change_the_score() -> None:
    step = np.array([1.0, 2.0, 0.0, 5.0])
    error = np.concatenate([np.abs(d["y"] - d["p"]).ravel() for d in CLIENTS])
    weight = np.concatenate(
        [np.broadcast_to(step[None, :, None], d["y"].shape).ravel() for d in CLIENTS]
    )
    seen = np.isfinite(error)
    options = {"weights": tuple(step), "weights_over": "horizon"}
    assert _score(name="WMAE", **options) == pytest.approx(
        (weight * error)[seen].sum() / weight[seen].sum()
    )
    with pytest.raises(ValueError, match="weights for"):
        _score(name="WMAE", weights=(1.0, 2.0, 3.0))

    y, e = _pool("y"), np.abs(_pool("y") - _pool("p"))
    assert _score(name="CriticalEvents", margin=0.8) == pytest.approx(
        100 * np.mean(e > 0.8)
    )
    assert _score(
        name="CriticalEvents", margin=10.0, error="percentage"
    ) == pytest.approx(100 * np.mean(100 * e / y > 10))
    assert _score(name="RTAE", regularisation=100.0) == pytest.approx(
        _per_series(lambda t, f, _: np.abs(t - f).mean() / 100)
    )
    wins = [
        np.nanmean(np.abs(d["y"] - d["p"]), 1)
        < np.nanmean(np.abs(d["y"] - d["naive"]), 1)
        for d in CLIENTS
    ]
    assert _score(name="PercentageBetter", unit="window") == pytest.approx(
        100 * np.concatenate([win.ravel() for win in wins]).mean()
    )


def test_the_benchmark_reads_nothing_from_the_forecast_origin_on() -> None:
    series = torch.arange(20.0)[:, None]
    ask = {
        "names": {"benchmark"},
        "target_rows": [11],
        "output_length": 5,
        "offset_length": 1,
        "seasonality": 2,
    }
    known = history(series=series, **ask)["benchmark"]
    series[10:] = torch.nan
    assert torch.equal(history(series=series, **ask)["benchmark"], known)
    assert known.flatten().tolist() == [9.0, 8.0, 9.0, 8.0, 9.0]


def test_a_missing_history_value_only_leaves_its_differences_out() -> None:
    series = torch.tensor([1.0, 2.0, torch.nan, 5.0, 8.0, 9.0])[:, None]
    past = history(
        names={"seasonal_scale", "history_mean"},
        series=series,
        target_rows=[5],
        output_length=1,
        offset_length=0,
        seasonality=1,
    )
    assert past["seasonal_scale"].item() == 2.0  # (1 + 3) / 2
    assert past["history_mean"].item() == 4.0


def test_rse_of_a_constant_target_is_undefined() -> None:
    metric = get(category="metrics", name="RSE")()
    metric.update(prediction=torch.rand(2, 3, 1), target=torch.ones(2, 3, 1))
    assert np.isnan(metric.compute())
