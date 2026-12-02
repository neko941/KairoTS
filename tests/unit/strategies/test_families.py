from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

from kairots.runtime.contracts import ClientState
from kairots.strategies.base import Strategy
from kairots.strategies.Decentralized import Decentralized
from kairots.strategies.DFedProx import DFedProx


def test_parent_families_that_override_one_hook_clash() -> None:
    class Keeper(Strategy):
        def initial_state(self, *, global_params: dict[str, Tensor]) -> ClientState:
            return ClientState(model_state=dict(global_params))

    class Holder(Strategy):
        def initial_state(self, *, global_params: dict[str, Tensor]) -> ClientState:
            return ClientState(extra={"held": dict(global_params)})

    with pytest.raises(TypeError, match="initial_state"):

        class Clash(Keeper, Holder):
            pass

    class Resolved(Keeper, Holder):
        def initial_state(self, *, global_params: dict[str, Tensor]) -> ClientState:
            return Holder.initial_state(self, global_params=global_params)

    assert "held" in Resolved().initial_state(global_params={}).extra


def test_disjoint_families_combine_and_proximal_term_is_half_mu_distance() -> None:
    strategy = DFedProx(config=DFedProx.Config(mu=4.0, topology="Ring"))
    assert type(strategy).exchange is Decentralized.exchange
    model = nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(3.0)
        model.bias.fill_(1.0)
    reference = {"weight": torch.zeros(1, 1), "bias": torch.zeros(1)}
    term = DFedProx.Client(mu=strategy.config.mu).proximal_term(
        model=model, reference_parameters=reference
    )
    assert term.item() == 20.0
