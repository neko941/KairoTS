from __future__ import annotations

import torch
from torch import Tensor

from kairots.learners.Gradient import Gradient
from kairots.metrics.MSE import MSE
from kairots.strategies.Ditto import Ditto


class _TinyModel(torch.nn.Module):
    def __init__(self, *, layer: torch.nn.Linear) -> None:
        super().__init__()
        self.layer = layer

    def forward(self, *, batch_x: Tensor) -> Tensor:
        return self.layer(batch_x)


def test_ditto_with_zero_personal_epochs_keeps_initial_personal_model() -> None:
    torch.manual_seed(42)
    linear = torch.nn.Linear(2, 1)
    model = _TinyModel(layer=linear)
    initial_personal = {
        key: value.detach().clone() for key, value in linear.state_dict().items()
    }
    initial_global = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    client = Ditto.Client(
        personal={key: value.clone() for key, value in initial_personal.items()},
        mu=0.1,
        personal_epochs=0,
    )
    learner = Gradient(config=Gradient.Config())
    optimizer = learner.optimizer(model=model)
    batches = [(torch.randn(4, 2), torch.randn(4, 1))]
    loss_function = MSE(config=MSE.Config())
    reference_parameters = {
        key: value.detach().clone() for key, value in initial_global.items()
    }
    client.fit(
        learner=learner,
        model=model,
        optimizer=optimizer,
        batches=batches,
        epochs=1,
        device=torch.device("cpu"),
        loss_function=loss_function,
        reference_parameters=reference_parameters,
    )
    for key, value in initial_personal.items():
        assert torch.equal(client.personal[key], value)
    assert any(
        not torch.equal(model.state_dict()[key], initial_global[key])
        for key in initial_global
    )


def test_ditto_proximal_term_pulls_personal_toward_global() -> None:
    torch.manual_seed(42)
    reference_parameters = {
        "layer.weight": torch.full((1, 2), 5.0),
        "layer.bias": torch.full((1,), 5.0),
    }
    initial_personal = {
        "layer.weight": torch.zeros((1, 2)),
        "layer.bias": torch.zeros((1,)),
    }
    batches = [(torch.randn(16, 2), torch.full((16, 1), -5.0))]
    learner = Gradient(config=Gradient.Config(learning_rate=0.001))
    loss_function = MSE(config=MSE.Config())

    linear_zero = torch.nn.Linear(2, 1)
    model_zero = _TinyModel(layer=linear_zero)
    optimizer_zero = learner.optimizer(model=model_zero)
    client_zero = Ditto.Client(
        personal={key: value.clone() for key, value in initial_personal.items()},
        mu=0.0,
        personal_epochs=1,
    )
    client_zero.fit(
        learner=learner,
        model=model_zero,
        optimizer=optimizer_zero,
        batches=batches,
        epochs=1,
        device=torch.device("cpu"),
        loss_function=loss_function,
        reference_parameters=reference_parameters,
    )

    linear_regularized = torch.nn.Linear(2, 1)
    model_regularized = _TinyModel(layer=linear_regularized)
    optimizer_regularized = learner.optimizer(model=model_regularized)
    client_regularized = Ditto.Client(
        personal={key: value.clone() for key, value in initial_personal.items()},
        mu=100.0,
        personal_epochs=1,
    )
    client_regularized.fit(
        learner=learner,
        model=model_regularized,
        optimizer=optimizer_regularized,
        batches=batches,
        epochs=1,
        device=torch.device("cpu"),
        loss_function=loss_function,
        reference_parameters=reference_parameters,
    )

    distance_zero = (
        torch.stack(
            [
                (client_zero.personal[key] - reference_parameters[key]).square().sum()
                for key in reference_parameters
            ]
        )
        .sum()
        .sqrt()
        .item()
    )
    distance_regularized = (
        torch.stack(
            [
                (client_regularized.personal[key] - reference_parameters[key])
                .square()
                .sum()
                for key in reference_parameters
            ]
        )
        .sum()
        .sqrt()
        .item()
    )
    assert distance_regularized < distance_zero
