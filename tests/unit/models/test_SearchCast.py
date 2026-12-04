from typing import Any

import pytest
import torch

from kairots.models.SearchCast import SearchCast


def _windows(
    *, series: torch.Tensor, context: int, output: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stride-1 windows in time order, as the Offline view gives them unshuffled."""
    size = context + output
    stacked = series.unfold(0, size, 1).permute(0, 2, 1)
    return stacked[:, :context].contiguous(), stacked[:, context:].contiguous()


def _series(*, steps: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    time = torch.arange(steps, dtype=torch.float32)
    noise = 0.05 * torch.randn(steps, 2, generator=generator)
    return (
        torch.stack([torch.sin(time / 4), torch.cos(time / 7) + 0.01 * time], dim=1)
        + noise
    )


def _config(**values: Any) -> SearchCast.Config:
    base: dict[str, Any] = {
        "input_length": 48,
        "output_length": 8,
        "input_channels": 2,
        "min_lookback": 8,
        "horizon_group_size": 4,
        "trials": 4,
        "folds": 3,
    }
    return SearchCast.Config(**(base | values))


def test_defaults_follow_reference() -> None:
    assert (SearchCast.Config().trials, SearchCast.Config().folds) == (30, 1)
    paper = SearchCast.Config(reference="paper")
    assert (paper.trials, paper.folds) == (20, 3)
    assert SearchCast.REQUIRES["learner.chronological"] == (True,)


@pytest.mark.parametrize("reference", ["code", "paper"])
@pytest.mark.parametrize("pool", [False, True])
def test_fit_forecasts_and_restores(reference: str, pool: bool) -> None:
    series = _series(steps=600, seed=0)
    train_x, train_y = _windows(series=series[:500], context=48, output=8)
    test_x, test_y = _windows(series=series[452:], context=48, output=8)
    config = _config(reference=reference, series_group_size=0, pool_series=pool)
    model = SearchCast(config=config)
    model.fit(batch_x=train_x, batch_y=train_y)
    forecast = model.forecasting(batch_x=test_x)
    assert forecast.shape == test_y.shape
    # Far better than predicting the last value.
    naive = test_x[:, -1:].expand_as(test_y)
    assert (forecast - test_y).square().mean() < 0.5 * (naive - test_y).square().mean()
    restored = SearchCast(config=config)
    restored.load_state_dict(model.state_dict())
    assert torch.equal(restored.forecasting(batch_x=test_x), forecast)


def test_seed_makes_fit_repeatable() -> None:
    series = _series(steps=400, seed=1)
    train_x, train_y = _windows(series=series, context=48, output=8)
    forecasts = []
    for _ in range(2):
        model = SearchCast(config=_config(seed=3, noise_type="time"))
        model.fit(batch_x=train_x, batch_y=train_y)
        forecasts.append(model.forecasting(batch_x=train_x[:5]))
    assert torch.equal(*forecasts)


def test_shuffled_windows_are_refused() -> None:
    train_x, train_y = _windows(series=_series(steps=300, seed=2), context=48, output=8)
    order = torch.randperm(train_x.shape[0], generator=torch.Generator().manual_seed(0))
    with pytest.raises(ValueError, match="chronological"):
        SearchCast(config=_config()).fit(batch_x=train_x[order], batch_y=train_y[order])


def test_local_scaler_appends_scale_without_intercept() -> None:
    from kairots.models.SearchCast import _features

    windows = torch.tensor([[1.0, 2.0, 3.0, 5.0]], dtype=torch.float64)
    setting = {
        "reference": "code",
        "scope": "local",
        "method": "mean",
        "context": 4,
        "ratio": 0.5,
    }
    features, center, scale, intercept = _features(
        windows=windows, setting=setting, center=0.0, scale=1.0, generator=None
    )
    assert not intercept and center.item() == 4.0 and scale.item() == 1.0
    torch.testing.assert_close(
        features,
        torch.tensor([[-3.0, -2.0, -1.0, 1.0, (1 + 1e-5) ** 0.5]], dtype=torch.float64),
    )
    setting["reference"] = "paper"
    features, center, scale, intercept = _features(
        windows=windows, setting=setting, center=0.0, scale=1.0, generator=None
    )
    root = (1 + 1e-5) ** 0.5
    assert not intercept and center.item() == 4.0
    torch.testing.assert_close(scale, torch.tensor([[root]], dtype=torch.float64))
    torch.testing.assert_close(
        features,
        torch.tensor(
            [[-3 / root, -2 / root, -1 / root, 1 / root, root]], dtype=torch.float64
        ),
    )


def test_batched_fit_matches_one_fit() -> None:
    train_x, train_y = _windows(series=_series(steps=400, seed=1), context=48, output=8)
    whole, batched = (SearchCast(config=_config(seed=3)) for _ in range(2))
    whole.fit(batch_x=train_x, batch_y=train_y)
    batched.fit_batches(
        batches=list(zip(train_x.split(97), train_y.split(97), strict=True))
    )
    assert torch.equal(
        whole.forecasting(batch_x=train_x[:5]), batched.forecasting(batch_x=train_x[:5])
    )


def test_windows_out_of_order_across_batches_are_refused() -> None:
    train_x, train_y = _windows(series=_series(steps=300, seed=2), context=48, output=8)
    batches = list(zip(train_x.split(50), train_y.split(50), strict=True))
    with pytest.raises(ValueError, match="chronological"):
        SearchCast(config=_config()).fit_batches(batches=[batches[1], batches[0]])
