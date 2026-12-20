"""ConvNeXt-BiLSTM (arXiv:2609.22141v1) and its training pieces: pos-weighted BCE, the weighted sampler, the four perturbations, the plateau schedule and layer-wise rates."""

import math
from typing import TYPE_CHECKING

import pytest
import torch

from kairots.augmentations.RandomPerturbations import RandomPerturbations
from kairots.data.views.Offline import Offline
from kairots.metrics.BinaryCrossEntropy import BinaryCrossEntropy
from kairots.schedulers.Plateau import Plateau

if TYPE_CHECKING:
    from kairots.models.ConvNeXtBiLSTM import ConvNeXtBiLSTM


def test_binary_cross_entropy_scores_the_logit_with_positive_weight() -> None:
    loss = BinaryCrossEntropy(config=BinaryCrossEntropy.Config(positive_weight=3.0))
    logit = torch.tensor([0.7, -1.2])
    scores = torch.stack((torch.zeros(2), logit), dim=1) + 5.0
    target = torch.tensor([1, 0])
    expected = (
        3.0 * -math.log(torch.sigmoid(logit[0]).item())
        - math.log(1 - torch.sigmoid(logit[1]).item())
    ) / 2
    assert loss(prediction=scores, target=target).item() == pytest.approx(expected)


def test_class_balanced_sampler_draws_classes_equally() -> None:
    labels = [1] * 10 + [0] * 990
    view = Offline(config=Offline.Config(class_balanced=True))
    drawn = torch.cat(
        [
            batch_y
            for _, batch_y in view.batches(
                values=torch.zeros(1000, 4, 1),
                windows=[(index, label) for index, label in enumerate(labels)],
                input_length=4,
                output_length=0,
                offset_length=0,
                batch_size=100,
                shuffle=True,
                generator=torch.Generator().manual_seed(0),
            )
        ]
    )
    assert len(drawn) == 1000
    assert 0.4 < drawn.float().mean().item() < 0.6


def test_perturbations_follow_their_probabilities() -> None:
    batch_x = torch.randn(4000, 64, 1, generator=torch.Generator().manual_seed(0))
    only_scale = RandomPerturbations.Config(
        noise_probability=0,
        shift_probability=0,
        scale_probability=0.2,
        frequency_probability=0,
    )
    out = RandomPerturbations(config=only_scale).apply(
        batch_x=batch_x, generator=torch.Generator().manual_seed(1)
    )
    ratio = out[:, 0, 0] / batch_x[:, 0, 0]
    changed = (ratio - 1).abs() > 1e-6
    assert 0.17 < changed.float().mean().item() < 0.23
    assert ((ratio[changed] >= 0.8 - 1e-5) & (ratio[changed] <= 1.2 + 1e-5)).all()
    # A shifted sample is a circular roll of its window.
    only_shift = RandomPerturbations.Config(
        noise_probability=0,
        shift_probability=1,
        scale_probability=0,
        frequency_probability=0,
    )
    rolled = RandomPerturbations(config=only_shift).apply(
        batch_x=batch_x[:3], generator=torch.Generator().manual_seed(2)
    )
    for row in range(3):
        assert any(
            torch.equal(rolled[row], batch_x[row].roll(shift, dims=0))
            for shift in range(-6, 7)
        )
    assert torch.equal(
        RandomPerturbations(
            config=RandomPerturbations.Config(
                noise_probability=0,
                shift_probability=0,
                scale_probability=0,
                frequency_probability=0,
            )
        ).apply(batch_x=batch_x, generator=torch.Generator()),
        batch_x,
    )


def test_plateau_cuts_the_rate_after_patience_updates_without_improvement() -> None:
    weight = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([weight], lr=1.0)
    scheduler = Plateau(config=Plateau.Config(factor=0.5, patience=1)).build(
        optimizer=optimizer, iterations=10
    )
    for loss in (1.0, 1.0, 1.0):
        scheduler.step(loss)
    assert optimizer.param_groups[0]["lr"] == 0.5
    assert Plateau.STEPS_ON_LOSS


def _model(*, attention: str = "both") -> "ConvNeXtBiLSTM":
    from kairots.models.ConvNeXtBiLSTM import ConvNeXtBiLSTM

    return ConvNeXtBiLSTM(
        config=ConvNeXtBiLSTM.Config(pretrained=False, attention=attention)  # pyright: ignore[reportArgumentType]
    )


def test_model_matches_the_papers_size_and_returns_the_logit_as_two_scores() -> None:
    pytest.importorskip("torchvision")
    model = _model()
    # Section III-F: 28.26 M parameters, 27.82 M of them in ConvNeXt.
    total = sum(parameter.numel() for parameter in model.parameters())
    backbone = sum(
        parameter.numel()
        for module in (model.features, model.norm)
        for parameter in module.parameters()
    )
    assert round(total / 1e6, 2) == 28.26
    assert round(backbone / 1e6, 2) == 27.82
    model.eval()
    scores = model(batch_x=torch.randn(2, 1280, 1))
    assert scores.shape == (2, 2)
    assert torch.equal(scores[:, 0], torch.zeros(2))


def test_scalogram_is_an_imagenet_normalized_viridis_image() -> None:
    pytest.importorskip("torchvision")
    model = _model()
    time = torch.arange(1280) / 256
    image = model.scalogram(signal=torch.sin(2 * math.pi * 10 * time)[None])
    assert image.shape == (1, 3, 224, 224)
    # Undo ImageNet normalization: every pixel is a Viridis colour.
    colours = (image * model.deviation + model.mean)[0].permute(1, 2, 0).reshape(-1, 3)
    nearest = torch.cdist(colours, model.viridis).min(dim=1).values
    assert nearest.max() < 1e-3
    # The 10 Hz row is the brightest (Viridis' last colour is yellow).
    rows = image[0, 0].mean(dim=1)
    peak = 224 - int(rows.argmax()) - 1
    frequencies = model.frequencies
    row_frequency = frequencies[int(peak / 224 * len(frequencies))]
    assert 7 < row_frequency < 14


def test_layer_wise_rates_span_the_papers_range() -> None:
    pytest.importorskip("torchvision")
    model = _model()
    groups = model.parameter_groups(learning_rate=8e-5)
    rates = [group["lr"] for group in groups]
    assert rates[0] == pytest.approx(5e-8) and rates[-2] == pytest.approx(8e-5)
    assert rates == sorted(rates)
    counted = sum(len(group["params"]) for group in groups)
    assert counted == len(list(model.parameters()))


@pytest.mark.parametrize(
    ("attention", "kept"), [("se", ["se"]), ("mhsa", ["mhsa"]), ("none", [])]
)
def test_table_iv_ablations_drop_their_block(
    *, attention: str, kept: list[str]
) -> None:
    pytest.importorskip("torchvision")
    model = _model(attention=attention)
    model.eval()
    calls: list[str] = []
    model.attention.register_forward_hook(lambda *_: calls.append("mhsa"))
    model.excitation.register_forward_hook(lambda *_: calls.append("se"))
    model(batch_x=torch.randn(1, 1280, 1))
    assert sorted(calls) == kept
