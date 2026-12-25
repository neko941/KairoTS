from __future__ import annotations

from typing import Any

import pytest
import torch

from kairots.models.FFTS import FFTS

SMALL: dict[str, Any] = {
    "input_length": 32,
    "output_length": 32,
    "patch_length": 8,
    "stride": 4,
    "d_model": 8,
    "d_ff": 16,
    "encoder_layers": 2,
    "attention_heads": 2,
    "dropout": 0.0,
}


def _trend(*, model: FFTS) -> Any:
    """The trend module of the first layer."""
    layer: Any = model.encoder[0]
    return layer.trend


def _model(**options: Any) -> FFTS:
    torch.manual_seed(0)
    return FFTS(config=FFTS.Config(**{**SMALL, **options})).eval()


@pytest.mark.parametrize("reference", ["paper", "code"])
def test_channels_do_not_mix_and_scale_returns(reference: str) -> None:
    model = _model(reference=reference)
    batch = torch.randn(3, 32, 2)
    changed = batch.clone()
    changed[..., 1] += torch.randn(3, 32)
    first, second = model(batch_x=batch), model(batch_x=changed)
    assert first.shape == (3, 32, 2)
    if reference == "paper":
        torch.testing.assert_close(first[..., 0], second[..., 0])
        assert not torch.allclose(first[..., 1], second[..., 1])
        torch.testing.assert_close(
            model(batch_x=batch * 50 + 7), first * 50 + 7, atol=1e-3, rtol=1e-3
        )


def test_only_the_code_form_depends_on_the_other_windows() -> None:
    batch = torch.randn(4, 32, 1)
    for reference, alone in (("paper", True), ("code", False)):
        model = _model(reference=reference)
        same = torch.allclose(
            model(batch_x=batch)[:1], model(batch_x=batch[:1]), atol=1e-5
        )
        assert same is alone


@pytest.mark.parametrize("top_k", [1, 3, 4])
def test_paper_weights_are_the_highest_softmax_values(top_k: int) -> None:
    module = _trend(model=_model(top_k=top_k))
    tokens = torch.randn(2, 8, 8)
    weights = module.weights(tokens=tokens)
    module.config.top_k = 4
    scores = module.weights(tokens=tokens)
    assert ((weights > 0).sum(-1) == top_k).all()
    torch.testing.assert_close(scores.sum(-1), torch.ones(2, 8))
    torch.testing.assert_close(
        weights.sort(-1).values[..., -top_k:], scores.sort(-1).values[..., -top_k:]
    )


def test_code_weights_reach_only_the_first_tokens() -> None:
    module = _trend(model=_model(reference="code", top_k=2))
    weights = module.weights(tokens=torch.randn(6, 8, 8))
    assert not weights[:, 4:].any() and not weights[..., 2:].any()


def test_ablations_drop_their_parameters() -> None:
    assert not [name for name in _model(experts=()).state_dict() if "trend" in name]
    fewer = _trend(model=_model(experts=("second", "minute", "hour")))
    assert len(fewer.experts) == 3
    assert _model(output_length=5)(batch_x=torch.randn(2, 32, 3)).shape == (2, 5, 3)


@pytest.mark.parametrize(
    "options",
    [
        {"d_model": 9, "attention_heads": 3},
        {"experts": ("week",)},
        {"experts": ("day", "day"), "top_k": 1},
        {"experts": ("day",), "top_k": 2},
        {"patch_length": 33},
        {"reference": "code", "stride": 16, "patch_length": 32},
    ],
)
def test_limits(options: Any) -> None:
    with pytest.raises(ValueError):
        FFTS.Config(**{**SMALL, **options})
