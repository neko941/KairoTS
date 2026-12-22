import pytest
import torch
from torch import Tensor

from kairots.augmentations.AmplitudeCensorSpike import AmplitudeCensorSpike, _spikes


def _apply(
    *, series: Tensor, amplitude: float = 0.0, censor: float = 0.0, spike: float = 0.0
) -> Tensor:
    config = AmplitudeCensorSpike.Config(
        amplitude_probability=amplitude,
        censor_probability=censor,
        spike_probability=spike,
    )
    batch_x, batch_y, target_b, mixing = AmplitudeCensorSpike(
        config=config
    ).apply_batch(
        batch_x=series[:, :90],
        batch_y=series[:, 90:],
        generator=torch.Generator().manual_seed(3),
    )
    assert torch.equal(batch_y, target_b)
    assert mixing == 1
    return torch.cat([batch_x, batch_y], dim=1)


def test_nothing_changes_at_zero_probability() -> None:
    series = torch.randn(4, 120, 2)
    assert torch.equal(_apply(series=series), series)


def test_amplitude_is_a_line_with_at_most_five_change_points() -> None:
    trend = _apply(series=torch.ones(32, 120, 1), amplitude=1.0)[..., 0]
    bends = (trend.diff(dim=1).diff(dim=1).abs() > 1e-4).sum(1)
    # A change point between two steps bends the line once.
    assert bends.max() <= 5
    assert trend.std(1).min() > 0


def test_censor_clips_one_side() -> None:
    series = torch.randn(64, 120, 1)
    clipped = _apply(series=series, censor=1.0)
    raised, lowered = (clipped > series).any(1), (clipped < series).any(1)
    assert not (raised & lowered).any()
    assert raised.any()
    assert lowered.any()
    missing = series.clone()
    missing[:, :9] = torch.nan
    assert torch.equal(_apply(series=missing, censor=1.0).isnan(), missing.isnan())


def test_spikes_repeat_and_reach_the_last_period() -> None:
    added = _apply(series=torch.zeros(64, 120, 1), spike=1.0)[..., 0]
    assert (added >= 0).all()
    assert (added.amax(1) >= 0.4).all()
    for seed in range(20):
        spikes = _spikes(length=700, generator=torch.Generator().manual_seed(seed))
        assert spikes[-512:].max() > 0


def test_covariate_input_is_refused() -> None:
    augmentation = AmplitudeCensorSpike(config=AmplitudeCensorSpike.Config())
    with pytest.raises(ValueError, match="every channel"):
        augmentation.apply_batch(
            batch_x=torch.randn(2, 8, 3),
            batch_y=torch.randn(2, 4, 1),
            generator=torch.Generator(),
        )
