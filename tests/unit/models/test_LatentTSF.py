from typing import Any

import pytest
import torch

from kairots.models.LatentTSF import LatentTSF


def config(**overrides: Any) -> LatentTSF.Config:
    values: dict[str, Any] = {
        "input_length": 48,
        "output_length": 12,
        "input_channels": 7,
        "d_model": 8,
        "d_ff": 16,
    }
    values.update(overrides)
    return LatentTSF.Config(**values)


@pytest.mark.parametrize("backbone", LatentTSF.BACKBONES)
def test_forecast_shapes_and_supervision(backbone: str) -> None:
    model = LatentTSF(config=config(backbone=backbone))
    batch_x, batch_y = torch.randn(4, 48, 7), torch.randn(4, 12, 7)
    model.train()
    latents, decoded = model(batch_x=batch_x)
    assert latents.shape == (4, 12, 8)
    assert decoded.shape == (4, 12, 7)
    latent_target, observation_target = model.supervision(
        batch_x=batch_x, batch_y=batch_y
    )
    assert latent_target.shape == (4, 12, 8)
    assert observation_target is batch_y
    model.eval()
    assert model(batch_x=batch_x).shape == (4, 12, 7)


def test_autoencoder_is_frozen_by_default() -> None:
    model = LatentTSF(config=config())
    frozen = [
        name
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    ]
    assert all(name.startswith("autoencoder.") for name in frozen)
    assert any(
        name.startswith("backbone.")
        for name, p in model.named_parameters()
        if p.requires_grad
    )


def test_trainability_ablation_switches() -> None:
    model = LatentTSF(config=config(freeze_encoder=False, freeze_decoder=False))
    trainable = {
        name.split(".")[0]
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    assert {"autoencoder", "backbone"} <= trainable


def test_autoencoder_stage() -> None:
    model = LatentTSF(config=config(stage="autoencoder"))
    batch_x, batch_y = torch.randn(4, 48, 7), torch.randn(4, 12, 7)
    model.train()
    assert model(batch_x=batch_x).shape == (4, 48, 7)
    assert model.supervision(batch_x=batch_x, batch_y=batch_y) is batch_x
    trainable = {
        name.split(".")[0]
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    assert trainable == {"autoencoder"}


def test_backbone_receives_the_latent_width() -> None:
    model = LatentTSF(config=config(backbone="iTransformer"))
    assert model.backbone.config.input_channels == model.config.d_model
    assert model.backbone.config.d_model == model.config.d_model


def test_latent_normalization_is_fixed_and_toggleable() -> None:
    model = LatentTSF(config=config(latent_normalization=True))
    assert model.latent_norm is not None
    assert not model.latent_norm.elementwise_affine
    assert model.latent_norm.normalized_shape == (config().d_model,)
    plain = LatentTSF(config=config())
    assert plain.latent_norm is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"backbone": "Autoformer"},
        {"stage": "pretrain"},
        {"heads": 0},
        {"d_model": 0},
        {"dropout": 1.0},
    ],
)
def test_config_guards(overrides: dict) -> None:
    with pytest.raises(ValueError):
        config(**overrides)


def test_gradient_learner_trains_the_latent_objective() -> None:
    from kairots.learners.Gradient import Gradient
    from kairots.metrics.PredictionAlignment import PredictionAlignment

    torch.manual_seed(0)
    time = torch.arange(400, dtype=torch.float32)
    series = torch.stack([torch.sin(2 * torch.pi * time / 24 + k) for k in range(3)], 1)
    windows = series.unfold(0, 60, 1).permute(0, 2, 1)
    batch_x, batch_y = windows[:, :48], windows[:, 48:60]
    model = LatentTSF(
        config=LatentTSF.Config(
            input_length=48,
            output_length=12,
            input_channels=3,
            d_model=8,
            d_ff=16,
            latent_normalization=False,
        )
    )
    loss_function = PredictionAlignment(config=PredictionAlignment.Config())
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=0.05
    )
    learner = Gradient(config=Gradient.Config())

    def train_once() -> float:
        return learner.fit_epoch(
            model=model,
            optimizer=optimizer,
            batches=[(batch_x, batch_y)],
            device=torch.device("cpu"),
            loss_function=loss_function,
            regularizer=lambda: 0.0,
        )

    first = train_once()
    last = min(train_once() for _ in range(50))
    assert last < first
    model.eval()
    decoded = model(batch_x=batch_x)
    assert torch.isfinite(decoded).all()


def test_the_decoder_can_reach_negative_values() -> None:
    torch.manual_seed(0)
    model = LatentTSF(config=config()).eval()
    assert (model(batch_x=torch.randn(4, 48, 7)) < 0).any()
