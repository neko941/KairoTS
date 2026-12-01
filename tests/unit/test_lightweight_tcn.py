from typing import Any

import pytest
import torch

from kairots.models.LightweightTCN import LightweightTCN


def test_parameter_count_matches_the_paper() -> None:
    model = LightweightTCN(config=LightweightTCN.Config())
    parameters = sum(weight.numel() for weight in model.parameters())
    statistics = sum(
        buffer.numel()
        for name, buffer in model.named_buffers()
        if name.endswith(("running_mean", "running_var"))
    )
    # Keras counts batch-norm statistics: 709,697 in Sec. 2.3.
    assert parameters + statistics == 709_697


@pytest.mark.parametrize(
    "options", [{}, {"squeeze_excitation": False}, {"dilated": False}]
)
def test_scores_are_zero_and_a_logit(options: dict[str, Any]) -> None:
    torch.manual_seed(0)
    model = LightweightTCN(config=LightweightTCN.Config(**options)).eval()
    scores = model(batch_x=torch.randn(3, 2048, 18))
    assert scores.shape == (3, 2)
    assert torch.equal(scores[:, 0], torch.zeros(3))
    assert torch.isfinite(scores).all()


def test_downsampling_halves_the_length_four_times() -> None:
    model = LightweightTCN(config=LightweightTCN.Config()).eval()
    features = model.blocks(model.stem(torch.randn(1, 18, 2048)))
    assert features.shape == (1, 256, 128)


def test_invalid_configs_raise() -> None:
    with pytest.raises(ValueError):
        LightweightTCN.Config(num_classes=3)
    with pytest.raises(ValueError):
        LightweightTCN.Config(dilations=(1, 2))
