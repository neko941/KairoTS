"""Every training loop shares one loss: supervision, mixed targets and auxiliary objectives."""

from typing import Any

import pytest
import torch
from torch import Tensor, nn

from kairots.learners.base import training_loss
from kairots.learners.Gradient import Gradient
from kairots.runtime.contracts import TrainingBatch
from kairots.strategies.APFL import APFL


class Auxiliary(nn.Module):
    """A linear model whose auxiliary objective dwarfs its forecast loss."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.additional_loss: Tensor | None = None

    def forward(self, *, batch_x: Tensor) -> Tensor:
        self.additional_loss = 1000.0 * self.linear.weight.square().sum()
        return self.linear(batch_x)


def _mse(*, prediction: Tensor, target: Tensor) -> Tensor:
    return (prediction - target).square().mean()


def test_supervision_mixing_and_auxiliary_loss_all_count() -> None:
    model: Any = nn.Identity()
    model.supervision = lambda *, batch_x, batch_y: batch_y + batch_x
    model.additional_loss = torch.tensor(10.0)
    ones = torch.ones(2, 3)
    loss = training_loss(
        model=model,
        prediction=torch.zeros(2, 3),
        batch_x=ones,
        batch=TrainingBatch(
            batch_x=ones, batch_y=ones, target_b=2 * ones, mixing=torch.tensor(0.25)
        ),
        device=torch.device("cpu"),
        loss_function=_mse,
    )
    # 0.25 * (1 + 1)^2 + 0.75 * (2 + 1)^2 + 10
    assert loss.item() == pytest.approx(17.75)
    assert model.additional_loss is None


def test_parallel_training_refuses_an_auxiliary_loss() -> None:
    model = Auxiliary()
    learner = Gradient(config=Gradient.Config(), parallel=True)
    with pytest.raises(RuntimeError, match="additional_loss is not supported"):
        learner.fit_epoch(
            model=model,
            optimizer=learner.optimizer(model=model),
            batches=[(torch.ones(2, 4), torch.ones(2, 4))],
            device=torch.device("cpu"),
            loss_function=_mse,
            regularizer=lambda: 0.0,
        )


def test_apfl_personal_model_trains_on_the_auxiliary_loss() -> None:
    torch.manual_seed(0)
    model = Auxiliary()
    start = {key: value.detach().clone() for key, value in model.state_dict().items()}
    learner = Gradient(config=Gradient.Config(learning_rate=1e-4))
    client = APFL.Client(personal=start, alpha=1.0, adaptive_alpha=False)
    client.fit(
        learner=learner,
        model=model,
        optimizer=learner.optimizer(model=model),
        batches=[(torch.zeros(2, 4), torch.zeros(2, 4))],
        epochs=1,
        device=torch.device("cpu"),
        loss_function=_mse,
        reference_parameters=start,
    )
    # Zero inputs give the weight no forecast gradient; only the auxiliary loss moves it.
    expected = start["linear.weight"] * (1 - 1e-4 * 2000.0)
    assert torch.allclose(client.personal["linear.weight"], expected)
