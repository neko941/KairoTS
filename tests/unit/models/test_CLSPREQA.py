"""CLSP-REQA (10.3389/fninf.2026.1888743): the ablations, REQA's layers, Eq 3's tiers and what each loss trains."""

from typing import Literal

import pytest
import torch
from torch.nn.functional import cross_entropy

from kairots.models.CLSPREQA import CLSPREQA, _fuse


def _model(**options: object) -> CLSPREQA:
    return CLSPREQA(config=CLSPREQA.Config(mamba_layers=1, **options))  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("components", ["mamba", "bilstm", "linear", "eclo"])
def test_every_ablation_scores_a_window(components: str) -> None:
    model = _model(components=components).eval()
    scores = model(batch_x=torch.randn(2, 2000, 16))
    assert scores.shape == (2, 2) and (scores[:, 0] == 0).all()
    assert (model.lstm is None) == (components == "mamba")
    assert (model.quality is None) == (components in ("mamba", "bilstm"))


def test_reqa_has_the_papers_layers() -> None:
    quality = _model().quality
    assert quality is not None
    # Conv 16 -> 32 (k 9), BN, conv 32 -> 16 (k 5), BN, FC 512 -> 64 -> 1 (Table 2).
    expected = (16 * 9 + 1) * 32 + 64 + (32 * 5 + 1) * 16 + 32 + 513 * 64 + 65
    assert sum(p.numel() for p in quality.parameters()) == expected
    assert quality(signal=torch.randn(2, 16, 2000)).shape == (2, 1)


@pytest.mark.parametrize("components", ["eclo", "linear"])
def test_fusion_matches_equation_3(components: Literal["eclo", "linear"]) -> None:
    config = CLSPREQA.Config(components=components)
    p, q = torch.meshgrid(
        torch.linspace(0.02, 0.98, 25), torch.linspace(0.02, 0.98, 25), indexing="ij"
    )
    expected = p * q
    if components == "eclo":
        tier = torch.where(q > 0.5, p * q**1.5, expected.clamp(max=0.3))
        expected = torch.where(q > 0.8, p, tier)
    actual = _fuse(probability=p.logit(), quality=q.logit(), config=config).sigmoid()
    assert torch.allclose(actual, expected, atol=1e-5)


def test_fusion_stays_finite_for_saturated_scores() -> None:
    extreme = torch.tensor([-200.0, 0.0, 200.0])
    p, q = torch.meshgrid(extreme, extreme, indexing="ij")
    for components in ("eclo", "linear"):
        config = CLSPREQA.Config(components=components)
        assert _fuse(probability=p, quality=q, config=config).isfinite().all()


@pytest.mark.parametrize("loss_on", ["p", "c"])
def test_reqa_learns_only_from_the_fused_loss(loss_on: str) -> None:
    torch.manual_seed(0)
    model = _model(loss_on=loss_on).train()
    x = torch.randn(4, 2000, 16)
    scores = model(batch_x=x)
    cross_entropy(scores, torch.tensor([0, 1, 0, 1])).backward()
    assert model.quality is not None
    learned = [p.grad is not None and p.grad.any() for p in model.quality.parameters()]
    assert any(learned) == (loss_on == "c")
    assert all(p.grad is not None for p in model.lstm.parameters())  # pyright: ignore[reportOptionalMemberAccess]
    # Outside training, either setting scores the fused c.
    model.eval()
    with torch.no_grad():
        p, q = model.logits(batch_x=x)
        assert q is not None
        fused = _fuse(probability=p, quality=q, config=model.config)
        assert torch.equal(model(batch_x=x)[:, 1:], fused)


def test_invalid_tiers_are_refused() -> None:
    with pytest.raises(ValueError, match="low < high"):
        CLSPREQA.Config(low=0.9)
