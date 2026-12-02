import pytest
import torch

from kairots.models.DLinear import DLinear
from kairots.registry import names


def test_dlinear_heads_dispatch_to_expected_shapes() -> None:
    assert DLinear.heads() == {
        "Forecasting",
        "Classification",
        "Quantile",
        "Gaussian",
    }
    shapes = {
        "Forecasting": (2, 5, 2),
        "Classification": (2, 3),
        "Quantile": (2, 5, 2, 4),
        "Gaussian": (2, 5, 2, 2),
    }
    batch_x = torch.zeros(2, 8, 2)
    for head, shape in shapes.items():
        model = DLinear(
            config=DLinear.Config(
                head=head,
                input_length=8,
                output_length=5,
                input_channels=2,
                moving_average_kernel=3,
                num_classes=3,
                num_quantiles=4,
            )
        )
        assert model(batch_x=batch_x).shape == shape


def test_dlinear_rejects_unimplemented_heads() -> None:
    with pytest.raises(ValueError, match="DLinear head must be one of"):
        DLinear(config=DLinear.Config(head="Samples"))


def test_dlinear_registry_tasks_follow_implemented_heads() -> None:
    for task in (
        "Forecasting",
        "Classification",
        "ProbabilisticForecasting",
        "LikelihoodForecasting",
    ):
        assert "DLinear" in names(category="models", task=task)
    assert "DLinear" not in names(category="models", task="Generation")
