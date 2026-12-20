import pytest
import torch
from torch.nn import functional

from kairots.metrics.SmoothL1 import SmoothL1


def test_smooth_l1_matches_torch_merges_and_skips_unscored() -> None:
    generator = torch.Generator().manual_seed(0)
    target = torch.randn(6, 4, 3, generator=generator)
    prediction = target + 0.3 * torch.randn(6, 4, 3, generator=generator)
    config = SmoothL1.Config(beta=0.1)
    reference = functional.smooth_l1_loss(prediction, target, beta=0.1)
    assert SmoothL1(config=config)(
        prediction=prediction, target=target
    ) == pytest.approx(reference.item())
    first, second, pooled = (
        SmoothL1(config=config),
        SmoothL1(config=config),
        SmoothL1(config=config),
    )
    first.update(prediction=prediction[:2], target=target[:2])
    second.update(prediction=prediction[2:], target=target[2:])
    pooled.update(prediction=prediction, target=target)
    first.merge(other=second)
    assert first.compute() == pytest.approx(pooled.compute())
    assert pooled.compute() == pytest.approx(reference.item())
    masked = target.clone()
    masked[0] = float("nan")
    expected = functional.smooth_l1_loss(prediction[1:], target[1:], beta=0.1)
    assert SmoothL1(config=config)(
        prediction=prediction, target=masked
    ) == pytest.approx(expected.item())
    with pytest.raises(ValueError, match="beta must be >= 0"):
        SmoothL1.Config(beta=-1.0)
