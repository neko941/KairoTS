"""Encode patches with xLSTM Large blocks and predict quantile levels of the patch after every token.

The network shared by `models/TiRex.py`, which documents it, and `models/TiRex2.py`, which adds variate mixing and another scaler.
In training mode it takes a whole series and returns the levels of every patch but the first."""

from dataclasses import dataclass
from typing import Annotated, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.RevIN import RevIN
from kairots.layers.xLSTMLargeBlock import ResidualProjection, xLSTMLargeBlock
from kairots.limits import Range, check
from kairots.models.base import Dropout, EmbeddingDimensions, EncoderDepth, Model


class NextPatchForecaster(Model):
    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model token width and d_ff hidden width of the input and output projections."""

        name: str = "NextPatchForecaster"
        head: str = "Quantile"
        input_length: Annotated[int, Range(low=1)] = 2048
        output_length: Annotated[int, Range(low=1)] = 64
        num_quantiles: Annotated[int, Range(low=1)] = 9
        patch_length: Annotated[int, Range(low=1)] = 32
        d_model: Annotated[int, Range(low=1)] = 512
        d_ff: Annotated[int, Range(low=1)] = 2048
        encoder_layers: Annotated[int, Range(low=1)] = 12
        heads: Annotated[int, Range(low=1)] = 4
        dropout: Annotated[float, Range(low=0.0, high=1.0, high_open=True)] = 0.0
        mlstm_at: tuple[int, ...] = ()
        rollout: Literal["masked", "autoregressive"] = "masked"

        def __post_init__(self) -> None:
            check(self)
            if self.d_model % (2 * self.heads):
                raise ValueError(f"{self.name} d_model must divide by 2 * heads")
            if any(not 0 <= index < self.encoder_layers for index in self.mlstm_at):
                raise ValueError(
                    f"{self.name} mlstm_at entries must lie in [0, encoder_layers)"
                )
            if self.rollout == "autoregressive" and self.num_quantiles % 2 == 0:
                raise ValueError(
                    f"{self.name} autoregressive rollout needs a median level"
                )

    # Upper clamp of the sLSTM forget gate, two-way time mixing: TiRex-2 only.
    FORGET_GATE_CLIP: float | None = None
    BIDIRECTIONAL = False

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        width, patch = config.d_model, config.patch_length
        self.patch_embedding = ResidualProjection(
            in_width=2 * patch,
            hidden=config.d_ff,
            out_width=width,
            dropout=config.dropout,
        )
        self.revin = RevIN(input_channels=1, skip_missing=True, minimum_deviation=1e-8)
        self.encoder = nn.ModuleList(
            xLSTMLargeBlock(
                cell="mLSTM" if index in config.mlstm_at else "sLSTM",
                d_model=width,
                heads=config.heads,
                block_index=index,
                block_count=config.encoder_layers,
                forget_gate_clip=self.FORGET_GATE_CLIP,
                bidirectional=self.BIDIRECTIONAL,
                dropout=config.dropout,
            )
            for index in range(config.encoder_layers)
        )
        self.encoder_norm = nn.RMSNorm(width, eps=1e-6)
        self.output_dropout = nn.Dropout(config.dropout)
        self.head = ResidualProjection(
            in_width=width,
            hidden=config.d_ff,
            out_width=patch * config.num_quantiles,
            dropout=config.dropout,
        )

    def quantile(self, *, batch_x: Tensor) -> Tensor:
        if self.training:
            return self.next_patches(series=batch_x)
        config = self.config
        if batch_x.ndim != 3 or batch_x.shape[1] < config.input_length:
            raise ValueError(
                f"{config.name} expects [batch, {config.input_length}, channels]"
            )
        return self.forecast(batch_x=batch_x)

    def forecast(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        patch = config.patch_length
        predicted_steps = -(-config.output_length // patch) * patch
        if config.rollout == "masked":
            missing = config.input_length + predicted_steps - batch_x.shape[1]
            series = functional.pad(batch_x, (0, 0, 0, missing), value=torch.nan)
            levels = self.next_patches(series=series)[:, -predicted_steps:]
            return levels[:, : config.output_length]
        series, parts = batch_x, []
        for _ in range(predicted_steps // patch):
            extended = functional.pad(series, (0, 0, 0, patch), value=torch.nan)
            parts.append(self.next_patches(series=extended)[:, -patch:])
            median = parts[-1][..., config.num_quantiles // 2]
            series = torch.cat([series, median], dim=1)
        return torch.cat(parts, dim=1)[:, : config.output_length]

    def next_patches(self, *, series: Tensor) -> Tensor:
        """Levels [batch, steps, channels, quantiles] of every patch after the first, each from the patches before it."""
        patch = self.config.patch_length
        batch, _, channels = series.shape
        padded = pad_to_patches(series=series, patch_length=patch)
        rows = self.scale(rows=padded.transpose(1, 2).flatten(0, 1))
        patches = rows.unflatten(-1, (-1, patch))
        present = patches.isfinite()
        tokens = self.patch_embedding(
            features=torch.cat(
                [patches.nan_to_num(nan=0.0), present.to(patches.dtype)], dim=-1
            )
        )
        # The last patch has no successor, but covariates that run backwards start from it.
        tokens = self.encode(tokens=tokens, series=series)[:, :-1]
        tokens = self.output_dropout(self.encoder_norm(tokens))
        levels = self.head(features=tokens).unflatten(-1, (-1, patch))
        levels = self.unscale(rows=levels.transpose(1, 2).flatten(2))
        return levels.unflatten(0, (batch, channels)).permute(0, 3, 1, 2)

    def encode(self, *, tokens: Tensor, series: Tensor) -> Tensor:
        for block in self.encoder:
            tokens = block(features=tokens)
        return tokens

    def scale(self, *, rows: Tensor) -> Tensor:
        """`rows` [series, steps] standardized one by one."""
        return self.revin(features=rows.unsqueeze(-1), mode="norm").squeeze(-1)

    def unscale(self, *, rows: Tensor) -> Tensor:
        """`rows` [series, quantiles, steps] back in the scale of the last `scale` call."""
        return self.revin(features=rows.transpose(1, 2), mode="denorm").transpose(1, 2)


def pad_to_patches(*, series: Tensor, patch_length: int) -> Tensor:
    """`series` [batch, steps, channels] with missing steps on the left up to a whole number of patches."""
    return functional.pad(
        series, (0, 0, -series.shape[1] % patch_length, 0), value=torch.nan
    )
