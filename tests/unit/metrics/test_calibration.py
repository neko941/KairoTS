"""ECE, the Brier score and temperature scaling against their formulas."""

import numpy as np
import pytest
import torch

from kairots.metrics.BrierScore import BrierScore
from kairots.metrics.ECE import ECE


def test_scores_match_their_formulas_and_merge_exactly() -> None:
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(400, 2, generator=generator) * 2
    labels = torch.randint(0, 2, (400,), generator=generator)
    p = logits.double().softmax(dim=1).numpy()
    y = labels.numpy()
    confidence, hits = p.max(axis=1), p.argmax(axis=1) == y
    ece = 0.0
    for low in range(15):
        inside = (confidence > low / 15) & (confidence <= (low + 1) / 15)
        if inside.any():
            gap = abs(hits[inside].mean() - confidence[inside].mean())
            ece += inside.mean() * gap
    for metric, expected in ((ECE, ece), (BrierScore, ((p[:, 1] - y) ** 2).mean())):
        first, second = metric(), metric()
        first.update(prediction=logits[:150], target=labels[:150])
        second.update(prediction=logits[150:], target=labels[150:])
        first.merge(other=second)  # pyright: ignore[reportArgumentType]
        assert first.compute() == pytest.approx(expected)
        with pytest.raises(ValueError, match="no observations"):
            metric().compute()


def test_temperature_recovers_the_factor_that_made_scores_overconfident() -> None:
    pytest.importorskip("scipy")
    from kairots.analysis.calibration import temperature

    generator = np.random.default_rng(0)
    logits = generator.normal(size=50_000) * 2
    labels = (generator.random(50_000) < 1 / (1 + np.exp(-logits))).astype(int)
    assert temperature(logits=3 * logits, labels=labels) == pytest.approx(3, rel=0.05)
    with pytest.raises(ValueError, match="both classes"):
        temperature(logits=logits, labels=np.ones(50_000))
