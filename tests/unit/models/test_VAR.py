"""VAR: layer math, the selection rules and a local run."""

from typing import Any

import pytest
import torch

from kairots import Experiment
from kairots.layers.VectorAutoregression import (
    fit_low_rank_sparse,
    project_tangent,
    truncate_rank,
)
from kairots.models.VAR import VAR


def _series(*, length: int = 400, channels: int = 3) -> torch.Tensor:
    """A stable VAR(1): rank-one dynamics plus one own-lag coefficient."""
    generator = torch.Generator().manual_seed(0)
    weights = torch.full((channels, channels), 0.2, dtype=torch.float64)
    weights[0, 0] += 0.3
    steps = [torch.zeros(channels, dtype=torch.float64)]
    for _ in range(length - 1):
        noise = torch.randn(channels, generator=generator, dtype=torch.float64)
        steps.append(steps[-1] @ weights + 0.1 * noise)
    return torch.stack(steps) + 5


def _windows(*, values: torch.Tensor, lags: int) -> tuple[torch.Tensor, torch.Tensor]:
    return values[:-1].unfold(0, lags, 1).transpose(1, 2), values[lags:, None]


@pytest.mark.parametrize(
    "estimator", ["low_rank_sparse", "low_rank", "sparse", "least_squares"]
)
def test_every_estimator_beats_the_mean(estimator: Any) -> None:
    batch_x, batch_y = _windows(values=_series(), lags=2)
    model = VAR(
        config=VAR.Config(input_length=2, input_channels=3, estimator=estimator)
    )
    loss = model.fit(batch_x=batch_x, batch_y=batch_y)
    assert loss < 0.9 * (batch_y - batch_y.mean(0)).square().mean()
    torch.testing.assert_close(
        (model(batch_x=batch_x) - batch_y).square().mean().item(), loss
    )


def test_least_squares_recovers_the_newest_lag_first() -> None:
    values = _series(length=20000)
    batch_x, batch_y = _windows(values=values, lags=2)
    model = VAR(
        config=VAR.Config(input_length=2, input_channels=3, estimator="least_squares")
    )
    model.fit(batch_x=batch_x, batch_y=batch_y)
    assert model.deviation[0, 0] == pytest.approx(0.5, abs=0.05)
    assert model.deviation[1, 2] == pytest.approx(0.2, abs=0.05)
    assert model.deviation[3:].abs().max() < 0.05


@pytest.mark.parametrize("bound_on", ["common", "deviation"])
def test_the_bound_holds_for_its_part(bound_on: Any) -> None:
    generator = torch.Generator().manual_seed(1)
    rows = torch.randn(200, 6, generator=generator, dtype=torch.float64)
    steps = rows @ torch.full((6, 3), 0.5, dtype=torch.float64)
    _, common, deviation = fit_low_rank_sparse(
        rows=rows,
        steps=steps,
        # Each case makes the bounded part the cheap one.
        low_rank_penalty=0.01 if bound_on == "common" else 5.0,
        sparse_penalty=1.0 if bound_on == "common" else 0.01,
        bound=0.1,
        bound_on=bound_on,
        max_iterations=3000,
    )
    if bound_on == "common":
        assert common.abs().max() == pytest.approx(0.1, abs=1e-6)
    else:
        assert torch.linalg.matrix_norm(deviation, ord=2) == pytest.approx(
            0.1, abs=1e-6
        )


def test_the_tangent_projection_keeps_low_rank_directions() -> None:
    generator = torch.Generator().manual_seed(2)
    base = truncate_rank(
        matrix=torch.randn(6, 4, generator=generator, dtype=torch.float64), rank=2
    )
    other = torch.randn(6, 4, generator=generator, dtype=torch.float64)
    torch.testing.assert_close(project_tangent(matrix=base, base=base, rank=2), base)
    once = project_tangent(matrix=other, base=base, rank=2)
    torch.testing.assert_close(project_tangent(matrix=once, base=base, rank=2), once)
    assert torch.linalg.matrix_rank(once) <= 4


def test_alone_it_needs_the_ordered_estimator(tmp_path: Any) -> None:
    values = {
        "data": {
            "source": {"name": "ETDataset", "download": False, "raw_path": "none"},
            "split": {
                "name": "CompleteWindowRatio",
                "input_length": 4,
                "output_length": 1,
            },
        },
        "model": {"name": "VAR"},
        "learner": {"name": "Estimator", "epochs": 1, "chronological": False},
        "strategy": {"name": "LocalOnly", "iterations": 1},
    }
    with pytest.raises(ValueError, match="chronological"):
        Experiment.from_dict(values=values)
