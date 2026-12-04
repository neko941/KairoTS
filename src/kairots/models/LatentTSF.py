"""Map observations to a latent state, forecast there, and decode the forecast.

Title: From Observations to States: Latent Time Series Forecasting
Authors: Yang et al.
Venue: International Conference on Machine Learning, 2026
DOI: none
Preprint: arXiv:2602.00297v2
Code: https://github.com/Muyiiiii/LatentTSF/tree/7c8ae947ee1220bf4e788ace6bc2f0f122cb26c2
ID: 8798
Family: Model > Latent
Tasks: Forecasting

A two-stage training paradigm that forecasts in a learned latent state, not the observation space.

Paper to code:

- The point-wise AutoEncoder (Eq. 1, Section 3.4 with the Appendix's 2-layer MLP modules) is `_AutoEncoder`.
  Its MLP `encoder` and `decoder` apply to every time step independently, with no temporal mixing.
- Stage 1 pre-trains the AutoEncoder alone on the reconstruction objective (Eq. 2) as a `stage="autoencoder"` run.
  There `forecasting` returns the reconstruction of the input window and `supervision` returns that same window.
  The reconstruction loss (MAE) therefore trains only the AutoEncoder.
- The frozen encoder maps lookback and target windows to latents (Section 3.4, `tab:common_params` Freeze AE True).
  `forecasting` encodes the lookback and `supervision` encodes the forecast target `Z_Y = E(Y)`.
- The latent backbone (Eq. 3, Section 3.5) is a registered forecasting model whose channel width becomes the latent width `d_model`.
  Only the paper's common hyperparameters (`tab:common_params`) are forwarded: `d_model`, `d_ff`, `encoder_layers`, `decoder_layers`, `heads`, `dropout`.
  Each goes only to a field that the backbone's Config declares.
- Eq. 5's loss is `metrics/PredictionAlignment`.
  Training returns the latent prediction and its decoded forecast, the tuple the loss consumes.
  Evaluation returns only the decoded forecast `Y_hat = D(Z_hat)` (Eq. 4), where MSE and MAE are scored.
- The fixed LayerNorm on the encoded lookback only is the official code's default (`use_latent_norm`); the latent target stays unnormalized.
- Options: `freeze_encoder` and `freeze_decoder` (both frozen by default, Sections 3.4 and 5.4).
  The metric's perceptual loss weight (Section 5.3.1) is off by default.

TimeXer, CMoS and TimeBase are paper backbones that KairoTS does not register, so `BACKBONES` lists the three it does.
The Latent Chaos analysis (Appendix B) measures representations and specifies nothing here.
"""

from dataclasses import dataclass, fields
from typing import Any

from torch import Tensor, nn

from kairots.models.base import Model
from kairots.registry import get


class LatentTSF(Model):
    GROUP = "Latent"
    BACKBONES = ("DLinear", "PatchTST", "iTransformer")

    @dataclass(kw_only=True)
    class Config:
        """Vaswani et al.: d_model is the latent width and d_ff the AutoEncoder hidden width."""

        name: str = "LatentTSF"
        head: str = "Forecasting"
        backbone: str = "DLinear"
        input_length: int = 96
        output_length: int = 96
        input_channels: int = 7
        d_model: int = 32
        d_ff: int = 64
        encoder_layers: int = 2
        decoder_layers: int = 1
        heads: int = 4
        dropout: float = 0.1
        stage: str = "forecasting"
        freeze_encoder: bool = True
        freeze_decoder: bool = True
        latent_normalization: bool = True

        def __post_init__(self) -> None:
            if self.stage not in ("autoencoder", "forecasting"):
                raise ValueError(
                    "LatentTSF stage must be 'autoencoder' or 'forecasting'"
                )
            if self.backbone not in LatentTSF.BACKBONES:
                raise ValueError(
                    f"LatentTSF backbone must be one of {list(LatentTSF.BACKBONES)}"
                )
            if (
                min(
                    self.input_length,
                    self.output_length,
                    self.input_channels,
                    self.d_model,
                    self.d_ff,
                )
                <= 0
            ):
                raise ValueError("LatentTSF dimensions must be positive")
            if self.encoder_layers < 1 or self.decoder_layers < 0 or self.heads < 1:
                raise ValueError(
                    "encoder_layers and heads must be positive and decoder_layers non-negative"
                )
            if not 0.0 <= self.dropout < 1.0:
                raise ValueError("dropout must be in [0, 1)")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.autoencoder = _AutoEncoder(config=config)
        self.backbone = _build_backbone(config=config)
        self.latent_norm = (
            nn.LayerNorm(config.d_model, elementwise_affine=False)
            if config.latent_normalization
            else None
        )
        self.autoencoder.encoder.requires_grad_(not config.freeze_encoder)
        self.autoencoder.decoder.requires_grad_(not config.freeze_decoder)
        if config.stage == "autoencoder":
            self.backbone.requires_grad_(False)

    def forecasting(self, *, batch_x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Training returns (latent prediction, decoded) for PredictionAlignment."""
        if self.config.stage == "autoencoder":
            return self.autoencoder.decode(
                latents=self.autoencoder.encode(batch_x=batch_x)
            )
        latents = self.autoencoder.encode(batch_x=batch_x)
        if self.latent_norm is not None:
            latents = self.latent_norm(latents)
        prediction = self.backbone(batch_x=latents)
        if self.training:
            return prediction, self.autoencoder.decode(latents=prediction)
        return self.autoencoder.decode(latents=prediction)

    def supervision(self, *, batch_x: Tensor, batch_y: Tensor) -> Any:
        if self.config.stage == "autoencoder":
            return batch_x
        return self.autoencoder.encode(batch_x=batch_y), batch_y


class _AutoEncoder(nn.Module):
    """Two-layer MLPs applied point-wise to each time step (Eq. 1; the Appendix's module and the official `my_AE.py` layer order)."""

    def __init__(self, *, config: LatentTSF.Config) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(config.input_channels, config.d_ff),
            nn.ReLU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.ReLU(),
            nn.Linear(config.d_ff, config.input_channels),
            nn.ReLU(),
        )

    def encode(self, *, batch_x: Tensor) -> Tensor:
        return self.encoder(batch_x)

    def decode(self, *, latents: Tensor) -> Tensor:
        return self.decoder(latents)


def _build_backbone(*, config: LatentTSF.Config) -> Model:
    """The registered forecasting model with its channel width replaced by the latent width (Eq. 3)."""
    model_type = get(category="models", name=config.backbone)
    settings = {
        "name": config.backbone,
        "head": "Forecasting",
        "input_length": config.input_length,
        "output_length": config.output_length,
        "input_channels": config.d_model,
        "output_channels": config.d_model,
        "d_model": config.d_model,
        "d_ff": config.d_ff,
        "encoder_layers": config.encoder_layers,
        "decoder_layers": config.decoder_layers,
        "attention_heads": config.heads,
        "dropout": config.dropout,
    }
    declared = {field.name for field in fields(model_type.Config)}
    return model_type(
        config=model_type.Config(
            **{name: value for name, value in settings.items() if name in declared}
        )
    )
