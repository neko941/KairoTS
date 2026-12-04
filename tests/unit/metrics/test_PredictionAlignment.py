import math
from typing import Any

import pytest
import torch

from kairots.metrics.PredictionAlignment import PredictionAlignment


def metric(**weights: Any) -> PredictionAlignment:
    return PredictionAlignment(config=PredictionAlignment.Config(**weights))


def expected_latent_loss(z: torch.Tensor, z_hat: torch.Tensor) -> float:
    squared = (z - z_hat).flatten(1).square().sum(1)
    cosine = (z * z_hat).flatten(1).sum(1) / (
        z.flatten(1).norm(dim=1) * z_hat.flatten(1).norm(dim=1)
    )
    return (10.0 * squared + 15.0 * (1 - cosine)).mean().item()


def test_tensor_branch_scores_observations_like_mse() -> None:
    prediction, target = torch.randn(4, 12, 7), torch.randn(4, 12, 7)
    assert math.isclose(
        metric()(prediction=prediction, target=target).item(),
        torch.nn.functional.mse_loss(prediction, target).item(),
    )


def test_tuple_branch_is_equation_five() -> None:
    torch.manual_seed(0)
    z, z_hat, decoded, observed = (torch.randn(4, 12, 8) for _ in range(4))
    value = metric()(prediction=(z_hat, decoded), target=(z, observed)).item()
    assert math.isclose(value, expected_latent_loss(z, z_hat), rel_tol=1e-6)


def test_perceptual_weight_adds_the_decoded_mse() -> None:
    torch.manual_seed(1)
    z, z_hat, decoded, observed = (torch.randn(4, 12, 8) for _ in range(4))
    plain = metric()(prediction=(z_hat, decoded), target=(z, observed))
    weighted = metric(perceptual_weight=2.0)(
        prediction=(z_hat, decoded), target=(z, observed)
    )
    assert math.isclose(
        (weighted - plain).item(),
        2.0 * (decoded - observed).square().mean().item(),
        rel_tol=1e-4,
    )


def test_weights_are_the_paper_defaults() -> None:
    defaults = PredictionAlignment.Config()
    assert (defaults.prediction_weight, defaults.alignment_weight) == (10.0, 15.0)
    assert defaults.perceptual_weight == 0.0


def test_update_merge_compute_pools_by_batch() -> None:
    first, second = torch.randn(4, 12, 8), torch.randn(8, 12, 8)
    left, right = metric(), metric()
    left.update(prediction=(first, first), target=(first.mul(0.9), first))
    right.update(prediction=(second, second), target=(second.mul(1.1), second))
    left.merge(other=right)
    assert left.count == 12
    assert math.isclose(
        left.compute(),
        (
            4 * expected_latent_loss(first.mul(0.9), first)
            + 8 * expected_latent_loss(second.mul(1.1), second)
        )
        / 12,
        rel_tol=1e-6,
    )


def test_tensor_prediction_needs_a_tensor_target() -> None:
    with pytest.raises(ValueError):
        metric()(prediction=torch.randn(2, 3, 4), target=(torch.randn(2, 3, 4),))  # pyright: ignore[reportArgumentType]


def test_registry_declares_the_loss_role() -> None:
    from kairots.registry import info

    constants = info(category="metrics", name="PredictionAlignment")
    assert constants["ROLES"] == ("loss",)
    assert constants["TASKS"] == ("Forecasting",)
    assert constants["DIRECTION"] == "min"
