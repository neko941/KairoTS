"""Estimators for vector autoregression `Y = X B`, shared by the `VAR` model and the `FedVAR` strategy.

A row of `X` holds the lags of one step, newest lag first; `B` has shape [lags * channels, channels].
Everything is float64 on the CPU."""

import math
from collections.abc import Callable

import torch
from torch import Tensor


def regression_rows(*, batch_x: Tensor, batch_y: Tensor) -> tuple[Tensor, Tensor]:
    """Lag rows [windows, lags * channels] and next steps [windows, channels]."""
    return batch_x.flip(1).flatten(1).double(), batch_y[:, 0].double()


def series_mean(*, batch_x: Tensor, batch_y: Tensor) -> Tensor:
    """Mean per channel of the series that windows with stride 1 were cut from, in time order."""
    return torch.cat((batch_x[0], batch_y[:, 0])).double().mean(dim=0)


def soft_threshold(*, matrix: Tensor, threshold: float) -> Tensor:
    return matrix.sign() * (matrix.abs() - threshold).clamp(min=0)


def shrink_singular_values(*, matrix: Tensor, threshold: float) -> Tensor:
    left, values, right = torch.linalg.svd(matrix, full_matrices=False)
    return (left * (values - threshold).clamp(min=0)) @ right


def truncate_rank(*, matrix: Tensor, rank: int) -> Tensor:
    """Best approximation of the given rank."""
    left, values, right = torch.linalg.svd(matrix, full_matrices=False)
    return (left[:, :rank] * values[:rank]) @ right[:rank]


def project_tangent(*, matrix: Tensor, base: Tensor, rank: int) -> Tensor:
    """Projection of `matrix` on the tangent space of the rank-`rank` matrices at `base`."""
    left, _, right = torch.linalg.svd(base, full_matrices=False)
    left, right = left[:, :rank], right[:rank]
    rows = left @ (left.T @ matrix)
    return rows + ((matrix - rows) @ right.T) @ right


def least_squares(*, rows: Tensor, steps: Tensor) -> Tensor:
    """Minimum-norm least squares."""
    return torch.linalg.lstsq(rows, steps, driver="gelsd").solution


def bic(*, rows: Tensor, steps: Tensor, weights: Tensor, freedom: int) -> float:
    count = len(rows)
    error = (steps - rows @ weights).square().mean().item()
    return count * math.log(error + 1e-12) + freedom * math.log(count)


def ratio_rank(*, common: Tensor, ridge: float, max_rank: int) -> int:
    """Rank at the largest drop between neighbouring singular values, with `ridge` added to both."""
    values = torch.linalg.svdvals(common)[:max_rank] + ridge
    if len(values) < 2:
        return 0
    return int((values[1:] / values[:-1]).argmin()) + 1


def fit_low_rank_sparse(
    *,
    rows: Tensor,
    steps: Tensor,
    low_rank_penalty: float,
    sparse_penalty: float,
    bound: float,
    bound_on: str,
    max_iterations: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """ADMM for `|Y - X(C + D)|² / n + low_rank_penalty |C|_* + sparse_penalty |D|_1`.

    Returns the fitted B, C and D.
    `bound_on="common"` clips the entries of C to [-bound, bound].
    `bound_on="deviation"` keeps the largest singular value of D at or below `bound`, through a copy of D."""
    count, width = rows.shape
    factor = torch.linalg.cholesky(
        2 / count * rows.T @ rows + torch.eye(width, dtype=rows.dtype)
    )
    moment = 2 / count * rows.T @ steps
    full = common = deviation = dual = copy = copy_dual = torch.zeros_like(moment)
    absolute = math.sqrt(moment.numel()) * 1e-4
    for _ in range(max_iterations):
        full = torch.cholesky_solve(moment + common + deviation - dual, factor)
        previous = common, deviation, copy
        common = shrink_singular_values(
            matrix=full - deviation + dual, threshold=low_rank_penalty
        )
        if bound_on == "common":
            common = common.clamp(-bound, bound)
            deviation = soft_threshold(
                matrix=full - common + dual, threshold=sparse_penalty
            )
            gap = full - common - deviation
            primal = gap.norm()
            change = (common - previous[0]).norm()
        else:
            deviation = soft_threshold(
                matrix=(full - common + dual + copy - copy_dual) / 2,
                threshold=sparse_penalty / 2,
            )
            left, values, right = torch.linalg.svd(
                deviation + copy_dual, full_matrices=False
            )
            copy = (left * values.clamp(max=bound)) @ right
            copy_dual = copy_dual + deviation - copy
            gap = full - common - deviation
            primal = gap.norm() + (deviation - copy).norm()
            change = (
                common - previous[0] + deviation - previous[1] + copy - previous[2]
            ).norm()
        dual = dual + gap
        largest = max(full.norm(), common.norm() + deviation.norm())
        if (
            primal <= absolute + 1e-3 * largest
            and change <= absolute + 1e-3 * dual.norm()
        ):
            break
    if bound_on == "common":
        return full, common, deviation
    return common + copy, common, copy


def fit_penalized(
    *,
    rows: Tensor,
    steps: Tensor,
    penalty: float,
    shrink: Callable[..., Tensor],
    max_iterations: int = 300,
    tolerance: float = 1e-6,
) -> Tensor:
    """ADMM for `|Y - X B|² / 2 + penalty P(B)`, where `shrink` is the proximal map of P."""
    factor = torch.linalg.cholesky(
        rows.T @ rows + torch.eye(rows.shape[1], dtype=rows.dtype)
    )
    moment = rows.T @ steps
    copy = dual = torch.zeros_like(moment)
    for _ in range(max_iterations):
        weights = torch.cholesky_solve(moment + copy - dual, factor)
        previous, copy = copy, shrink(matrix=weights + dual, threshold=penalty)
        dual = dual + weights - copy
        primal = (weights - copy).norm() / max(1.0, weights.norm(), copy.norm())
        change = (copy - previous).norm() / max(1.0, dual.norm())
        if primal <= tolerance and change <= tolerance:
            break
    return copy


def fit_deviation(
    *,
    rows: Tensor,
    steps: Tensor,
    common: Tensor,
    penalty: float,
    iterations: int,
    step_size: float | None,
) -> Tensor:
    """FISTA for `|Y - X(common + D)|² / n + penalty |D|_1` from D = 0; None takes the step 1 / L."""
    count = len(rows)
    gram = 2 / count * rows.T @ rows
    moment = 2 / count * rows.T @ steps - gram @ common
    step = step_size or 1 / (torch.linalg.matrix_norm(gram, ord=2).item() + 1e-12)
    deviation = ahead = torch.zeros_like(common)
    momentum = 1.0
    for _ in range(iterations):
        previous, deviation = (
            deviation,
            soft_threshold(
                matrix=ahead - step * (gram @ ahead - moment),
                threshold=step * penalty,
            ),
        )
        if not torch.isfinite(deviation).all():
            return previous
        following = (1 + math.sqrt(1 + 4 * momentum**2)) / 2
        ahead = deviation + (momentum - 1) / following * (deviation - previous)
        momentum = following
    return deviation
