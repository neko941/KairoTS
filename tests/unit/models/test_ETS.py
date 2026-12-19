import numpy as np
import pytest
import torch

from kairots.models.ETS import ETS, _admissible, _Kind, _likelihood, forecast


def test_ets_simple_smoothing_likelihood_matches_a_hand_recursion() -> None:
    values = np.array([[10.0, 12.0, 11.0, 13.0, 12.5]])
    config = ETS.Config(seasonality=1)
    kind = _Kind(error="A", trend="N", season="N", damped=False)
    likelihood, (level, _, _) = _likelihood(
        config=config,
        kind=kind,
        values=values,
        lengths=np.array([5]),
        points=np.array([[0.3, 10.0]]),
        period=1,
    )
    current, squares = 10.0, 0.0
    for value in values[0]:
        error = value - current
        squares += error**2
        current += 0.3 * error
    assert likelihood[0] == pytest.approx(5 * np.log(squares))
    assert level[0] == pytest.approx(current)


def test_ets_picks_a_seasonal_model_for_a_seasonal_series() -> None:
    steps = np.arange(48)
    noise = np.random.default_rng(0).normal(0, 0.5, len(steps))
    values = 100 + 0.5 * steps + 10 * np.sin(2 * np.pi * steps / 12) + noise
    config = ETS.Config(seasonality=12, output_length=12)
    predicted = forecast(config=config, series=[values])[0]
    future = np.arange(48, 60)
    truth = 100 + 0.5 * future + 10 * np.sin(2 * np.pi * future / 12)
    assert np.abs(predicted - truth).mean() < 2.0


def test_ets_repeats_a_constant_series_and_needs_finite_values() -> None:
    config = ETS.Config(seasonality=1, output_length=3)
    assert np.array_equal(
        forecast(config=config, series=[np.full(8, 5.0)]), [[5.0] * 3]
    )
    with pytest.raises(ValueError):
        forecast(config=config, series=[np.array([])])


def test_ets_admissible_region_matches_the_classic_bounds() -> None:
    kind = _Kind(error="A", trend="A", season="N", damped=False)
    alpha = np.array([0.5, 2.5, 0.5])
    beta = np.array([0.2, 0.1, 3.5])
    ones = np.ones(3)
    allowed = _admissible(
        kind=kind, alpha=alpha, beta=beta, gamma=0 * ones, phi=ones, period=1
    )
    # Undamped Holt is stable for 0 < alpha < 2 and 0 < beta < 4 - 2 alpha.
    assert allowed.tolist() == [True, False, False]


def test_ets_fits_windows_and_looks_up_forecasts_by_series() -> None:
    model = ETS(config=ETS.Config(input_length=20, output_length=4, seasonality=1))
    series = [torch.arange(1, 17, dtype=torch.float32) * scale for scale in (1.0, 2.0)]
    batches = [
        (
            torch.cat((torch.full((8,), float("nan")), values[:-4]))[:, None][None],
            values[-4:, None][None],
        )
        for values in series
    ]
    model.fit_batches(batches=batches)
    inputs = torch.stack(
        [
            torch.cat((torch.full((4,), float("nan")), values))[:, None]
            for values in series
        ]
    )
    output = model.forecasting(batch_x=inputs)
    assert output.shape == (2, 4, 1)
    assert torch.allclose(output[1, :, 0], torch.arange(17, 21) * 2.0, atol=0.5)
