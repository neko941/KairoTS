from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch


def _official(pred: np.ndarray, true: np.ndarray) -> dict[str, Any]:
    """Zaiwen/XLinear@8398e656 utils/metrics.py, with numpy's Pearson r for scipy's."""
    p, t = pred.flatten(), true.flatten()
    r = np.corrcoef(p, t)[0, 1]
    return {
        "NSE": 1 - np.sum((true - pred) ** 2) / np.sum((true - np.mean(true)) ** 2),
        "KGE": 1
        - math.sqrt(
            (r - 1) ** 2
            + (np.std(p) / np.std(t) - 1) ** 2
            + (p.mean() / t.mean() - 1) ** 2
        ),
        "MAPE": np.mean(np.abs((pred - true) / true)),
    }


@pytest.mark.parametrize("name", ["NSE", "KGE", "MAPE"])
def test_merged_batches_match_the_official_formulas(name: str) -> None:
    from kairots.registry import get

    generator = torch.Generator().manual_seed(0)
    target = torch.rand(6, 5, 2, generator=generator) + 0.5
    prediction = target + 0.1 * torch.randn(6, 5, 2, generator=generator)
    metric_type = get(category="metrics", name=name)
    first, second = (
        metric_type(config=metric_type.Config()),
        metric_type(config=metric_type.Config()),
    )
    first.update(prediction=prediction[:4], target=target[:4])
    second.update(prediction=prediction[4:], target=target[4:])
    first.merge(other=second)
    expected = float(
        _official(prediction.double().numpy(), target.double().numpy())[name]
    )
    assert first.compute() == pytest.approx(expected, rel=1e-10)


def test_undefined_cases() -> None:
    from kairots.metrics.KGE import KGE
    from kairots.metrics.MAPE import MAPE
    from kairots.metrics.NSE import NSE

    constant = torch.ones(4, 3, 1)
    for metric_type in (NSE, KGE):
        metric = metric_type()
        metric.update(prediction=constant * 2, target=constant)
        assert math.isnan(metric.compute())
        with pytest.raises(ValueError):
            metric_type().compute()
    mape = MAPE()
    mape.update(prediction=constant, target=torch.zeros(4, 3, 1))
    assert math.isinf(mape.compute())
    masked = NSE()
    target = torch.tensor([[1.0], [2.0], [float("nan")], [4.0]])
    masked.update(prediction=target.nan_to_num(9.0), target=target)
    assert masked.compute() == 1.0
