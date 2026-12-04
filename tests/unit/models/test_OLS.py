from typing import Any, Literal

import pytest
import torch

from kairots.layers.LeastSquares import LeastSquares
from kairots.models.OLS import OLS
from kairots.models.OLSIN import OLSIN


def _windows(
    *, steps: int = 300, channels: int = 3, length: int = 24, horizon: int = 6
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    series = torch.randn(steps, channels, dtype=torch.float64).cumsum(dim=0)
    windows = series.unfold(0, length + horizon, 1)  # [N, C, L + T]
    return windows[..., :length].transpose(1, 2), windows[..., length:].transpose(1, 2)


def _model(
    normalization: Literal["none", "instance", "mean"] = "none", **fields: Any
) -> LeastSquares:
    shape: dict[str, Any] = dict(input_length=24, output_length=6, input_channels=3)
    if normalization == "none":
        return OLS(config=OLS.Config(**shape, **fields))
    return OLSIN(config=OLSIN.Config(normalization=normalization, **shape, **fields))


def _design(
    batch_x: torch.Tensor, normalization: str
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = batch_x.transpose(1, 2).reshape(-1, batch_x.shape[1])
    mean = rows.mean(dim=1, keepdim=True)
    if normalization == "none":
        return torch.cat([rows, torch.ones_like(mean)], dim=1), torch.zeros_like(mean)
    centered = rows - mean
    if normalization == "mean":
        return torch.cat([centered, torch.ones_like(mean)], dim=1), mean
    deviation = (centered.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt()
    return torch.cat([centered, deviation], dim=1), mean


@pytest.mark.parametrize("normalization", ["none", "instance", "mean"])
def test_each_variant_is_the_least_squares_fit(
    normalization: Literal["none", "instance", "mean"],
) -> None:
    batch_x, batch_y = _windows()
    model = _model(normalization=normalization)
    model.fit(batch_x=batch_x, batch_y=batch_y)
    design, level = _design(batch_x, normalization)
    target = batch_y.transpose(1, 2).reshape(-1, 6) - level
    # Centered windows sum to zero, so the design is rank deficient.
    # Only the SVD driver is exact then; deterministic mode switches the default.
    solution = torch.linalg.lstsq(design, target, driver="gelsd").solution
    expected = design @ solution + level
    got = model(batch_x=batch_x).transpose(1, 2).reshape(-1, 6)
    assert torch.allclose(got, expected, atol=1e-8)


def test_ridge_penalizes_weights_but_not_the_intercept() -> None:
    batch_x, batch_y = _windows()
    model = _model(normalization="none", ridge=50.0)
    model.fit(batch_x=batch_x, batch_y=batch_y)
    rows = batch_x.transpose(1, 2).reshape(-1, 24)
    target = batch_y.transpose(1, 2).reshape(-1, 6)
    centered, centered_target = rows - rows.mean(0), target - target.mean(0)
    weight = torch.linalg.solve(
        centered.T @ centered + 50.0 * torch.eye(24, dtype=torch.float64),
        centered.T @ centered_target,
    )
    assert torch.allclose(model.weight[0], weight, atol=1e-8)
    assert torch.allclose(model.bias[0], target.mean(0) - rows.mean(0) @ weight)


def test_normalized_variants_follow_a_level_shift() -> None:
    batch_x, batch_y = _windows()
    for normalization in ("instance", "mean"):
        model = _model(normalization=normalization)
        model.fit(batch_x=batch_x, batch_y=batch_y)
        assert torch.allclose(
            model(batch_x=batch_x + 7.0), model(batch_x=batch_x) + 7.0, atol=1e-8
        )


def test_individual_fits_one_model_per_channel() -> None:
    batch_x, batch_y = _windows()
    model = _model(individual=True)
    model.fit(batch_x=batch_x, batch_y=batch_y)
    single = OLS(config=OLS.Config(input_length=24, output_length=6, input_channels=1))
    single.fit(batch_x=batch_x[..., 1:2], batch_y=batch_y[..., 1:2])
    assert model.weight.shape == (3, 24, 6)
    assert torch.allclose(
        model(batch_x=batch_x)[..., 1:2], single(batch_x=batch_x[..., 1:2]), atol=1e-8
    )


def test_subsampling_keeps_the_configured_rows() -> None:
    batch_x, batch_y = _windows()
    full, sampled = _model(), _model(max_train_samples=100)
    full.fit(batch_x=batch_x, batch_y=batch_y)
    torch.manual_seed(1)
    sampled.fit(batch_x=batch_x, batch_y=batch_y)
    assert not torch.allclose(full.weight, sampled.weight)
    again = _model(max_train_samples=100)
    torch.manual_seed(1)
    again.fit(batch_x=batch_x, batch_y=batch_y)
    assert torch.equal(again.weight, sampled.weight)


def test_table2_configs_cover_both_paper_rows() -> None:
    from kairots.__main__ import experiments

    runs = [
        run
        for name in ("OLS", "OLSIN")
        for _, run in experiments(
            path=f"configs/reproduce/{name}/Table2-{name}-Weather.json", arguments=[]
        )
    ]
    assert {run.model.name for run in runs} == {"OLS", "OLSIN"}
    assert all(run.model.individual and run.model.input_length == 720 for run in runs)


def test_table3_configs_use_the_published_ridge_strengths() -> None:
    from kairots.__main__ import experiments

    for name, strength in (("ETTh1", 25000.0), ("Traffic", 500.0)):
        path = f"configs/reproduce/OLSIN/Table3-OLSIN-{name}.json"
        for _, run in experiments(path=path, arguments=[]):
            assert run.model.name == "OLSIN" and run.model.normalization == "instance"
            assert run.model.ridge == strength


@pytest.mark.parametrize("individual", [False, True])
def test_batched_fit_matches_one_fit_and_samples_the_same_rows(
    individual: bool,
) -> None:
    from kairots.layers.LeastSquares import _solve

    batch_x, batch_y = _windows()
    batch_x, batch_y = batch_x.float(), batch_y.float()
    whole, batched = (
        _model(max_train_samples=100, individual=individual) for _ in range(2)
    )
    torch.manual_seed(1)
    whole.fit(batch_x=batch_x, batch_y=batch_y)
    torch.manual_seed(1)
    batched.fit_batches(
        batches=list(zip(batch_x.split(50), batch_y.split(50), strict=True))
    )
    assert torch.equal(whole.weight, batched.weight)
    assert torch.equal(whole.bias, batched.bias)
    if individual:
        return
    # The kept rows are those a draw over [channel, window] rows picks, in its order.
    rows = batch_x.permute(2, 0, 1).reshape(-1, 24).double()
    futures = batch_y.permute(2, 0, 1).reshape(-1, 6).double()
    torch.manual_seed(1)
    keep = torch.randperm(rows.shape[0])[:100]
    weight, bias = _solve(
        features=rows[keep], target=futures[keep], ridge=0.0, intercept=True
    )
    assert torch.equal(whole.weight[0], weight)
    assert torch.equal(whole.bias[0], bias)
