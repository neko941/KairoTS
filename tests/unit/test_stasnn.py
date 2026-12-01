from typing import Any

import pytest
import torch

from kairots.models.STASNN import _LIF, STASNN


def test_parameter_count_matches_paper() -> None:
    model = STASNN(config=STASNN.Config())
    # Paper Sec. 3.4: 10.6 K parameters.
    assert sum(weight.numel() for weight in model.parameters()) == 10585


@pytest.mark.parametrize(
    ("spatial", "temporal"),
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_variants_give_class_scores(*, spatial: bool, temporal: bool) -> None:
    model = STASNN(config=STASNN.Config(spatial=spatial, temporal=temporal))
    scores = model(batch_x=torch.randn(3, 256, 22))
    assert scores.shape == (3, 2)
    scores.sum().backward()
    backbone: Any = model.backbones[0]
    assert backbone.body[0].weight.grad is not None


def test_lif_integrates_fires_and_resets_by_subtraction() -> None:
    lif = _LIF(config=STASNN.Config())
    # tau 2: potential 0.8, then 0.8 + (1.6 - 0.8) / 2 = 1.2 fires and keeps 0.2.
    spikes = lif(torch.tensor([[[1.6, 1.6, 0.0]]]))
    assert spikes.tolist() == [[[0.0, 1.0, 0.0]]]
    memoryless = _LIF(config=STASNN.Config(tau=1.0))
    assert memoryless(torch.tensor([[[0.9, 0.9, 1.0]]])).tolist() == [[[0.0, 0.0, 1.0]]]


def test_surrogate_gradient_is_sigmoid_derivative() -> None:
    lif = _LIF(config=STASNN.Config())
    values = torch.tensor([[[2.0]]], requires_grad=True)
    lif(values).sum().backward()
    # Potential 1.0 at threshold: alpha * 0.25, through the 1 / tau input scale.
    assert values.grad is not None
    assert values.grad.item() == pytest.approx(2.0 * 0.25 / 2.0)


def test_rejects_heads_that_do_not_divide_channels() -> None:
    with pytest.raises(ValueError, match="divide"):
        STASNN.Config(heads=4)
