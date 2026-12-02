from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

from kairots.learners.Gradient import Gradient
from kairots.metrics.MSE import MSE
from kairots.runtime.contracts import ClientState, Message, Result


def test_fedpmt_trains_only_its_suffix_and_averages_who_trained() -> None:
    from kairots.strategies.FedPMT import FedPMT

    strategy = FedPMT(config=FedPMT.Config())
    groups = ["first", "second", "third"]
    assert strategy.trainable(client_id=0, groups=groups) == ["third"]
    assert strategy.trainable(client_id=4, groups=groups) == ["second", "third"]
    with pytest.raises(ValueError, match="depths"):
        FedPMT(config=FedPMT.Config(depths=(4,))).trainable(client_id=0, groups=groups)

    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.first = nn.Linear(2, 2)
            self.second = nn.Linear(2, 2)

        def forward(self, *, batch_x: Tensor) -> Tensor:
            return self.second(self.first(batch_x))

    torch.manual_seed(0)
    model = Tiny()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    learner = Gradient(config=Gradient.Config(learning_rate=0.1))
    client = FedPMT.Client(client_id=0, trainable=strategy.trainable)
    client.fit(
        learner=learner,
        model=model,
        optimizer=learner.optimizer(model=model),
        batches=[(torch.randn(4, 2), torch.randn(4, 2))],
        epochs=1,
        device=torch.device("cpu"),
        loss_function=MSE(config=MSE.Config()),
        reference_parameters=before,
    )
    assert client.trained == ["second.weight", "second.bias"]
    assert torch.equal(model.first.weight, before["first.weight"])
    assert not torch.equal(model.second.weight, before["second.weight"])

    results = [
        Result(
            operation_id=(0, index, "fit"),
            uplink=Message(sender="client:0", receiver="server", tensors=tensors),
            state=ClientState(version=1),
            metrics={},
            train_samples=count,
        )
        for index, tensors, count in (
            (0, {"a": torch.tensor([2.0])}, 1),
            (1, {"a": torch.tensor([4.0]), "b": torch.tensor([7.0])}, 9),
        )
    ]
    merged = strategy.aggregate(
        uplinks=[result.uplink for result in results],
        global_params={
            "a": torch.tensor([0.0]),
            "b": torch.tensor([0.0]),
            "c": torch.tensor([5.0]),
        },
    )
    assert [merged[name].item() for name in "abc"] == [3.0, 7.0, 5.0]
