import numpy as np
import pytest
import torch

from kairots.layers.FittedSeries import Series, series_key
from kairots.layers.SmoothedRecurrent import Network, run_job, walk
from kairots.models.ESRNN import ESRNN


def _items(*, count: int = 5, period: int = 4) -> list[Series]:
    generator = np.random.default_rng(0)
    items = []
    for index in range(count):
        steps = np.arange(30 + 7 * index)
        values = (
            (100 + 2 * steps)
            * (1 + 0.2 * np.sin(2 * np.pi * steps / period))
            * np.exp(generator.normal(0, 0.02, len(steps)))
        ).astype(np.float32)
        covariates = np.eye(6, dtype=np.float32)[index % 6]
        items.append(
            Series(key=series_key(values=values), values=values, covariates=covariates)
        )
    return items


def _config(**fields: object) -> ESRNN.Config:
    settings: dict[str, object] = {
        "input_length": 60,
        "max_length": 60,
        "output_length": 8,
        "window": 4,
        "categories": 6,
        "input_channels": 7,
        "training_epochs": 3,
        "averaged_epochs": 2,
        "runs": 1,
        "nets": 3,
        "top": 2,
    }
    settings.update(fields)
    return ESRNN.Config(**settings)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "cell,dilations,periods",
    [
        ("standard", ((1, 2), (4, 8)), (4,)),
        ("residual", ((1, 3, 6, 12),), (4,)),
        ("attentive", ((1, 6),), ()),
        ("standard", ((1, 4), (8, 12)), (4, 6)),
    ],
)
def test_esrnn_batched_walk_matches_one_series_at_a_time(
    *, cell: str, dilations: tuple[tuple[int, ...], ...], periods: tuple[int, ...]
) -> None:
    config = _config(
        cell=cell,
        dilations=dilations,
        season_lengths=periods,
        noise=0.0,
        state_penalty=1.0,
        level_penalty=50.0,
    )
    torch.manual_seed(0)
    network = Network(config=config)
    items = _items()
    rows = torch.randn(len(items), 1 + len(periods) + sum(periods)) * 0.3 + 0.5
    whole = walk(
        config=config, network=network, items=items, rows=rows, train_noise_only=True
    )
    for index, item in enumerate(items):
        one = walk(
            config=config,
            network=network,
            items=[item],
            rows=rows[index : index + 1],
            train_noise_only=True,
        )
        assert torch.allclose(
            one.objectives, whole.objectives[index : index + 1], rtol=1e-5
        )
        assert np.allclose(one.forecasts, whole.forecasts[index : index + 1], rtol=1e-5)


def test_esrnn_non_seasonal_level_is_simple_exponential_smoothing() -> None:
    from kairots.layers.SmoothedRecurrent import smooth

    config = _config(season_lengths=())
    values = torch.tensor([[10.0, 12.0, 11.0, 13.0]])
    rows = torch.tensor([[0.0]])
    levels, seasons = smooth(config=config, values=values, rows=rows)
    assert seasons == []
    expected = [10.0]
    for value in values[0, 1:].tolist():
        expected.append(0.5 * value + 0.5 * expected[-1])
    assert torch.allclose(levels[0], torch.tensor(expected))


@pytest.mark.parametrize("ensemble", ["simple", "specialists"])
def test_esrnn_runs_repeat_and_forecast_every_series(*, ensemble: str) -> None:
    config = _config(ensemble=ensemble, series_batch=2)
    items = _items(count=6)
    first, loss = run_job((config, items, 0))
    second, _ = run_job((config, items, 0))
    assert first.shape == (6, 8) and np.isfinite(first).all() and np.isfinite(loss)
    assert np.array_equal(first, second)


def test_esrnn_fits_windows_and_looks_up_forecasts_by_series() -> None:
    config = _config(categories=0, input_channels=1, input_length=50, max_length=50)
    model = ESRNN(config=config)
    items = _items(count=3)
    batches = []
    for item in items:
        history = torch.as_tensor(item.values)
        padded = torch.cat((torch.full((58 - len(history),), float("nan")), history))
        batches.append((padded[:-8, None][None], padded[-8:, None][None]))
    model.fit_batches(batches=batches)
    test_inputs = torch.stack(
        [
            torch.cat(
                (
                    torch.full((50 - len(item.values[-50:]),), float("nan")),
                    torch.as_tensor(item.values[-50:]),
                )
            )[:, None]
            for item in reversed(items)
        ]
    )
    output = model.forecasting(batch_x=test_inputs)
    assert output.shape == (3, 8, 1)
    assert torch.allclose(output[0, :, 0], model.forecasts[2])
    with pytest.raises(KeyError):
        model.forecasting(batch_x=test_inputs[:, 1:] * 2)


def test_esrnn_rejects_inconsistent_settings() -> None:
    with pytest.raises(ValueError, match="input_channels"):
        _config(categories=6, input_channels=1)
    with pytest.raises(ValueError, match="averaged_epochs"):
        _config(training_epochs=2, averaged_epochs=2)
    with pytest.raises(ValueError, match="seasonal periods"):
        _config(season_lengths=(4, 12, 24))
