from __future__ import annotations

import torch
from torch import Tensor, nn

from kairots.strategies.base import Strategy
from kairots.strategies.FedAvg import FedAvg


def test_fedprox_client_can_add_proximal_term_without_worker_changes() -> None:
    class FedProx(FedAvg):
        class Client(Strategy.Client):
            def proximal_term(
                self, *, model: nn.Module, reference_parameters: dict[str, Tensor]
            ) -> Tensor:
                return sum(
                    (
                        (parameter - reference_parameters[name].to(parameter.device))
                        .square()
                        .sum()
                        for name, parameter in model.named_parameters()
                    ),
                    torch.zeros(()),
                )

    model = nn.Linear(1, 1)
    reference = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    with torch.no_grad():
        next(model.parameters()).add_(1)
    assert (
        FedProx.Client()
        .proximal_term(model=model, reference_parameters=reference)
        .item()
        > 0
    )
