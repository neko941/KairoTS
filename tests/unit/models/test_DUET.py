from typing import Any

import pytest
import torch

from kairots.models.DUET import DUET


def _model(**fields: Any) -> DUET:
    base = dict(
        input_length=32,
        output_length=8,
        input_channels=3,
        d_model=16,
        d_ff=32,
        encoder_layers=1,
        attention_heads=2,
        dropout=0.0,
        head_dropout=0.0,
        hidden_width=16,
        experts=3,
        moving_average=5,
    )
    return DUET(config=DUET.Config(**{**base, **fields}))


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"form": "official"},
        {"experts_per_window": 2},
        {"channel_independent": False},
        {"channel_strategy": "full"},
        {"channel_strategy": "independent"},
        {"distance": "euclidean"},
        {"distance_domain": "time"},
        {"input_channels": 1},
    ],
)
def test_every_option_trains_and_reports_the_router_loss(
    fields: dict[str, Any],
) -> None:
    torch.manual_seed(0)
    model = _model(**fields)
    batch_x = torch.randn(4, 32, model.config.input_channels)
    output = model(batch_x=batch_x)
    assert output.shape == (4, 8, model.config.input_channels)
    assert model.additional_loss is not None
    (output.square().mean() + model.additional_loss).backward()
    assert model.router.distribution_fit[0].weight.grad is not None
    assert torch.isfinite(model.eval()(batch_x=batch_x)).all()
    assert model.additional_loss is None


def test_paper_form_ignores_the_level_and_scale_of_a_window() -> None:
    # The official form routes on the raw window, so a shift changes the experts.
    torch.manual_seed(0)
    batch_x = torch.randn(16, 32, 3)
    for form in ("paper", "official"):
        model = _model(form=form, channel_strategy="independent").eval()
        shifted = model(batch_x=100 * batch_x + 50)
        same = torch.allclose(shifted, 100 * model(batch_x=batch_x) + 50, atol=0.1)
        assert same is (form == "paper")


def test_expert_mixing_acts_in_evaluation_only_in_the_paper_form() -> None:
    torch.manual_seed(0)
    batch_x = torch.randn(4, 32, 3)
    for form in ("paper", "official"):
        model = _model(form=form, channel_strategy="independent").eval()
        before = model(batch_x=batch_x)
        with torch.no_grad():
            model.expert_mixing.copy_(torch.eye(3).roll(1, dims=0))
        assert torch.equal(before, model(batch_x=batch_x)) is (form == "official")


def test_channel_strategies_separate_or_mix_channels() -> None:
    torch.manual_seed(0)
    batch_x = torch.randn(4, 32, 3)
    changed = batch_x.clone()
    changed[..., 0] += torch.randn(4, 32)
    for strategy in ("independent", "full"):
        model = _model(channel_strategy=strategy).eval()
        same = torch.allclose(
            model(batch_x=batch_x)[..., 1:], model(batch_x=changed)[..., 1:], atol=1e-6
        )
        assert same is (strategy == "independent")
