"""Refine a linear forecast with sLSTM blocks that read the variates in order, seen from two views.

Title: xLSTM-Mixer: Multivariate Time Series Forecasting by Mixing via Scalar Memories
Authors: Kraus et al.
Venue: Conference on Neural Information Processing Systems, 2025
DOI: none
Preprint: arXiv:2410.16928v4
Code: https://github.com/mauricekraus/xlstm-mixer/tree/730b0531aa9456e498765028f3c22ca3677de42e
ID: 33455
Family: Model > Recurrent > xLSTM, Model > Linear > Trained
Tasks: Forecasting

The default configuration is the paper's full model (Sec. 3):

- RevIN per window and variate, undone on the forecast.
  `revin_affine` true (the default) is the paper's learnable scale and shift; the released model has none.
- An NLinear forecast: one linear map over time shared by all variates, around the detached last value.
- A shared linear up-projection from `output_length` to `d_model` (`encoder_embedding`).
- `initial_tokens` learned tokens in front of the variates, dropped after the blocks.
  The paper describes one; the official scripts use one to three.
- `encoder_layers` sLSTM blocks that stride over the variates, one token per variate, then a LayerNorm.
- A second view with the latent dimensions of every token reversed, initial tokens included, through the same blocks.
  It is not a reversed variate order.
- One linear layer from both views to `output_length`, shared by all variates.

The other values follow the official code (`models/xlstm_mixer.py`) and the paper's ablations (Sec. 4.5):

- `forecast` "DLinear" splits the window by a moving average of 25 steps with one linear map per part.
  "none" removes the time mixing, so the up-projection reads the window itself.
- `cell` "mLSTM" uses mLSTM blocks (the official ablation has 4 heads and a convolution kernel of 4).
  "none" keeps the linear forecast and the two projections only.
- `initial_tokens` 0 removes the initial tokens.
- `second_view` "zeros" is the paper's ablation, which puts zeros in the second view's place.
  "none" also shrinks the last layer to one view (the official `backcast=False`).
- `stride_over` "time" makes the blocks read the latent dimensions in order, with all variates as one token.
- `packing` joins that many variates into one token (official code only, without initial tokens).
  The official code splits the tokens in another order than it joins them, so part k of token v forecasts variate v * `packing` + k.

`d_ff` is the feed-forward width: the official code rounds 1.3 times the token width up to a multiple of 64.
The token width is `d_model * packing`, or `input_channels + initial_tokens` for `stride_over` "time".
The LSTM and GRU cells, more than two views, the quantile head and the classification head have no released code and are not included.
"""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Annotated, Literal

import torch
from torch import Tensor, nn

from kairots.layers.RevIN import RevIN
from kairots.layers.SeriesDecomposition import decompose
from kairots.layers.TemporalLinear import TemporalLinear
from kairots.layers.xLSTMBlock import xLSTMBlock, xLSTMLayerNorm
from kairots.limits import Range, check
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
)


class xLSTMMixer(Model):
    GROUP = ("Recurrent > xLSTM", "Linear > Trained")

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model up-projection width and d_ff feed-forward width."""

        name: str = "xLSTMMixer"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 512
        output_length: Annotated[int, Range(low=1)] = 96
        input_channels: Annotated[int, Range(low=1)] = 7
        # Width each variate's forecast is projected up to: one token before packing.
        d_model: Annotated[int, Range(low=1)] = 256
        d_ff: Annotated[int, Range(low=1)] = 384
        encoder_layers: Annotated[int, Range(low=1)] = 1
        heads: Annotated[int, Range(low=1)] = 8
        conv1d_kernel_size: Annotated[int, Range(low=0)] = 0
        dropout: Annotated[float, Range(low=0.0, high=1.0, high_open=True)] = 0.1
        initial_tokens: Annotated[int, Range(low=0)] = 1
        revin_affine: bool = True
        forecast: Literal["NLinear", "DLinear", "none"] = "NLinear"
        cell: Literal["sLSTM", "mLSTM", "none"] = "sLSTM"
        second_view: Literal["reversed", "zeros", "none"] = "reversed"
        stride_over: Literal["variate", "time"] = "variate"
        packing: Annotated[int, Range(low=1)] = 1

        def __post_init__(self) -> None:
            check(self)
            if self.input_channels % self.packing:
                raise ValueError("xLSTMMixer packing must divide input_channels")
            if self.packing > 1 and (self.stride_over == "time" or self.initial_tokens):
                raise ValueError(
                    "xLSTMMixer packing needs stride_over 'variate' and no initial tokens"
                )
            if self.cell == "none":
                if (
                    self.forecast != "NLinear"
                    or self.initial_tokens
                    or self.second_view != "zeros"
                    or self.stride_over == "time"
                    or self.packing > 1
                ):
                    raise ValueError(
                        "xLSTMMixer cell 'none' needs forecast 'NLinear', second_view 'zeros' "
                        "and no initial tokens, time stride or packing"
                    )
            elif self.token_width % self.heads:
                raise ValueError(
                    f"xLSTMMixer token width {self.token_width} must divide by heads"
                )

        @property
        def token_width(self) -> int:
            if self.stride_over == "time":
                return self.input_channels + self.initial_tokens
            return self.token_width_of_initial

        @property
        def token_width_of_initial(self) -> int:
            """An initial token is as wide as the variate tokens it is put in front of."""
            return self.d_model * self.packing

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: xLSTMMixer.Config = config
        self.revin = RevIN(
            input_channels=config.input_channels,
            affine=config.revin_affine,
            detach_scale=True,
        )
        maps = {"NLinear": ("last",), "DLinear": ("seasonal", "trend"), "none": ()}
        self.temporal = nn.ModuleDict(
            {
                part: TemporalLinear(
                    input_length=config.input_length,
                    output_length=config.output_length,
                    input_channels=config.input_channels,
                    individual=False,
                )
                for part in maps[config.forecast]
            }
        )
        self.encoder_embedding = nn.Sequential(
            OrderedDict(
                value=nn.Linear(
                    config.input_length
                    if config.forecast == "none"
                    else config.output_length,
                    config.d_model,
                )
            )
        )
        self.initial_tokens = nn.Parameter(
            torch.randn(config.initial_tokens, config.token_width_of_initial) * 0.01
        )
        cell = config.cell
        self.encoder = nn.ModuleList(
            []
            if cell == "none"
            else [
                xLSTMBlock(
                    cell=cell,
                    d_model=config.token_width,
                    d_ff=config.d_ff,
                    heads=config.heads,
                    conv1d_kernel_size=config.conv1d_kernel_size,
                    dropout=config.dropout,
                    block_index=index,
                    block_count=config.encoder_layers,
                    bias=True,
                )
                for index in range(config.encoder_layers)
            ]
        )
        self.encoder_norm: nn.Module = (
            nn.Identity()
            if cell == "none"
            else xLSTMLayerNorm(width=config.token_width)
        )
        views = 1 if config.second_view == "none" else 2
        self.head = nn.Linear(views * config.d_model, config.output_length)

    def _initial_forecast(self, *, features: Tensor) -> Tensor:
        """`[B, L, V]` to `[B, V, output_length]`, or `[B, V, L]` without time mixing."""
        if self.config.forecast == "NLinear":
            last = features[:, -1:].detach()
            features = self.temporal["last"](batch_x=features - last) + last
        elif self.config.forecast == "DLinear":
            seasonal, trend = decompose(features=features, kernel=25)
            features = self.temporal["seasonal"](batch_x=seasonal) + self.temporal[
                "trend"
            ](batch_x=trend)
        return features.transpose(1, 2)

    def _encode(self, *, tokens: Tensor) -> Tensor:
        for block in self.encoder:
            tokens = block(features=tokens)
        return self.encoder_norm(tokens)

    def _refine(self, *, tokens: Tensor) -> Tensor:
        """`[B, V, d_model]` to `[B, V, views * d_model]`."""
        config = self.config
        batch_size, variates, _ = tokens.shape
        if config.packing > 1:
            # Variate k * (V / packing) + v is part k of token v.
            groups = tokens.unflatten(1, (config.packing, -1))
            tokens = groups.permute(0, 2, 3, 1).flatten(2)
        initial = self.initial_tokens.expand(batch_size, -1, -1)
        tokens = torch.cat([initial, tokens], dim=1)
        latent = -1
        if config.stride_over == "time":
            tokens, latent = tokens.transpose(1, 2), 1
        views = []
        if config.second_view == "reversed":
            views.append(self._encode(tokens=tokens.flip(latent)))
        views.insert(0, self._encode(tokens=tokens))
        if config.second_view == "zeros":
            views.append(torch.zeros_like(views[0]))
        features = torch.cat(views, dim=latent)
        if config.stride_over == "time":
            features = features.transpose(1, 2)
        features = features[:, config.initial_tokens :]
        if config.packing > 1:
            # Official order: part k of token v becomes output v * packing + k.
            groups = features.unflatten(2, (-1, config.packing))
            features = groups.transpose(2, 3).reshape(batch_size, variates, -1)
        return features

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        if batch_x.ndim != 3 or tuple(batch_x.shape[1:]) != (
            config.input_length,
            config.input_channels,
        ):
            raise ValueError(
                f"xLSTMMixer expects [batch, {config.input_length}, {config.input_channels}]"
            )
        features = self.revin(features=batch_x, mode="norm")
        tokens = self.encoder_embedding(self._initial_forecast(features=features))
        forecast = self.head(self._refine(tokens=tokens)).transpose(1, 2)
        return self.revin(features=forecast, mode="denorm")
