"""Read trends at several timescales with a mixture of experts inside a patch Transformer.

Title: Federated Foundation Models on Heterogeneous Time Series
Authors: Chen et al.
Venue: AAAI Conference on Artificial Intelligence, 2025
DOI: none
Preprint: arXiv:2412.08906v1
Code: https://github.com/shengchaochen82/FFTS/tree/19def0872f382b7a8d382fa920d51c239c2099b5
ID: 4469
Family: Model > Transformer > Patch tokens
Tasks: Forecasting, Imputation, Anomaly detection

Every channel is one series, and all channels share the network.
Each window is normalized, its last value is repeated for one `stride`, and a linear layer turns overlapping patches into tokens.
`encoder_layers` Transformer layers follow, then a linear head over all tokens writes the window or the forecast.

Every layer holds the adaptive trend-awareness module, a mixture with one expert per entry of `experts`.
A gate splits the tokens into a moving average (`kernel_size`) and the rest, maps both and adds them.
Its softmax weighs the experts, and only the `top_k` highest count.

`reference` selects the paper or the published code where they differ:

| Part | `"paper"` | `"code"` |
|---|---|---|
| Place of the module | between the attention and its residual sum | a third block after the feed-forward one |
| Expert | one linear layer | a two-layer network with dropout and a trained scale |
| Experts that count | the `top_k` highest of each token | the first `top_k` by position, and only for as many leading tokens as there are experts |
| Weights | the softmax values | rescaled over the batch, so a forecast depends on the other windows |
| Fusion | a feed-forward block over the weighted sum | none |
| Normalization | trained scale and offset | neither |

The code's selection comes from a mask that is written along the token axis.

The paper names the fusion layer "FFN" without its shape; here it is the Transformer's feed-forward block with width `d_ff`.
Decomposition width, gate layers, positions and the window head follow the code, since the paper leaves them open.
The paper's separate downstream head is not described well enough to build, so every task uses the linear head.

The paper's ablations are `experts: []` (no module), `experts` without one name, and `top_k` from 1 to 4.
Pretraining is the `Imputation` task with `segment_length`; other tasks start from that run with the `Pretrained` initializer.
"""

from dataclasses import dataclass
from typing import Annotated, Literal

import torch
from torch import Tensor, nn

from kairots.layers.Attention import Attention
from kairots.layers.FeedForward import FeedForward
from kairots.layers.PositionalEmbedding import sinusoid
from kairots.layers.RevIN import RevIN
from kairots.layers.SeriesDecomposition import decompose
from kairots.limits import Range, check
from kairots.models.base import (
    Dropout,
    EmbeddingDimensions,
    EncoderDepth,
    Model,
)

# official code: the first value of each expert's trained scale.
SCALES = {"second": 0.1, "minute": 0.3, "hour": 0.5, "day": 1.0}


class FFTS(Model):
    GROUP = "Transformer > Patch tokens"
    TASKS = ("Forecasting", "Imputation")

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """`d_model` is the token width and `d_ff` the width inside the feed-forward block (Vaswani et al., 2017)."""

        name: str = "FFTS"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 512
        output_length: Annotated[int, Range(low=1)] = 512
        input_channels: Annotated[int, Range(low=1)] = 1
        patch_length: Annotated[int, Range(low=1)] = 16
        stride: Annotated[int, Range(low=1)] = 8
        d_model: Annotated[int, Range(low=2)] = 1024
        d_ff: Annotated[int, Range(low=1)] = 512
        encoder_layers: Annotated[int, Range(low=1)] = 12
        attention_heads: Annotated[int, Range(low=1)] = 8
        dropout: float = 0.1
        reference: Literal["paper", "code"] = "paper"
        experts: tuple[str, ...] = ("second", "minute", "hour", "day")
        top_k: Annotated[int, Range(low=1)] = 3
        kernel_size: Annotated[int, Range(low=1)] = 25

        def __post_init__(self) -> None:
            check(self)
            self.experts = tuple(self.experts)
            if self.patch_length > self.input_length:
                raise ValueError("FFTS patch_length exceeds input_length")
            if self.d_model % self.attention_heads or self.d_model % 2:
                raise ValueError(
                    "FFTS d_model must be even and divide by attention_heads"
                )
            if len(set(self.experts)) != len(self.experts) or set(self.experts) - set(
                SCALES
            ):
                raise ValueError(f"FFTS experts must be distinct names of {[*SCALES]}")
            if self.experts and self.top_k > len(self.experts):
                raise ValueError("FFTS top_k exceeds the number of experts")
            if self.reference == "code" and self.patches < len(self.experts):
                raise ValueError(
                    "FFTS with reference 'code' needs a patch for every expert"
                )

        @property
        def patches(self) -> int:
            return (self.input_length - self.patch_length) // self.stride + 2

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: FFTS.Config = config
        self.revin = RevIN(
            input_channels=1, affine=config.reference == "paper", detach_scale=True
        )
        self.embedding = nn.Linear(config.patch_length, config.d_model, bias=False)
        self.position: Tensor
        self.register_buffer(
            "position",
            sinusoid(rows=config.patches, width=config.d_model),
            persistent=False,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.encoder = nn.ModuleList(
            _Layer(config=config) for _ in range(config.encoder_layers)
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model * config.patches, config.output_length)
        # Reads [d_model, patches] flattened, d_model-major (see the naming rule).
        setattr(self.head, "width_major", True)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        batch, _, channels = batch_x.shape
        series = batch_x.transpose(1, 2).flatten(0, 1).unsqueeze(-1)
        series = self.revin(features=series, mode="norm").squeeze(-1)
        series = torch.cat([series, series[:, -1:].expand(-1, config.stride)], dim=1)
        patches = series.unfold(-1, config.patch_length, config.stride)
        tokens = self.dropout(self.embedding(patches) + self.position)
        for layer in self.encoder:
            tokens = layer(tokens)
        output = self.dropout(self.head(self.norm(tokens).transpose(1, 2).flatten(1)))
        output = self.revin(features=output.unsqueeze(-1), mode="denorm")
        return output.view(batch, channels, -1).transpose(1, 2)


class _Layer(nn.Module):
    """Self-attention and a feed-forward block with post-norm residual sums, and the trend module."""

    def __init__(self, *, config: FFTS.Config) -> None:
        super().__init__()
        self.after = config.reference == "code"
        width = config.d_model
        self.attention = Attention(
            d_model=width,
            heads=config.attention_heads,
            sparse=False,
            dropout=config.dropout,
        )
        self.attention_norm = nn.LayerNorm(width)
        self.feedforward = FeedForward(
            d_model=width, d_ff=config.d_ff, dropout=config.dropout
        )
        self.feedforward_norm = nn.LayerNorm(width)
        self.trend = _TrendModule(config=config) if config.experts else None
        self.trend_norm = (
            nn.LayerNorm(width) if self.trend is not None and self.after else None
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, tokens: Tensor) -> Tensor:  # positional: nn.Module call.
        context = self.attention(queries=tokens, keys=tokens, values=tokens)
        if self.trend is not None and not self.after:
            context = self.trend(context)
        tokens = self.attention_norm(tokens + self.dropout(context))
        tokens = self.feedforward_norm(tokens + self.feedforward(tokens))
        if self.trend is not None and self.trend_norm is not None:
            tokens = self.trend_norm(tokens + self.trend(tokens))
        return tokens


class _TrendModule(nn.Module):
    """A gate over the trend and seasonal part of the tokens, and the experts it weighs."""

    def __init__(self, *, config: FFTS.Config) -> None:
        super().__init__()
        self.config = config
        width, hidden = config.d_model, config.d_model // 2
        self.trend = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden))
        self.seasonal = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden))
        self.gate = nn.Sequential(nn.ReLU(), nn.Linear(hidden, len(config.experts)))
        paper = config.reference == "paper"
        self.experts = nn.ModuleList(
            nn.Linear(width, width) if paper else _ScaledExpert(name=name, width=width)
            for name in config.experts
        )
        self.fusion = (
            FeedForward(d_model=width, d_ff=config.d_ff, dropout=config.dropout)
            if paper
            else nn.Identity()
        )

    def weights(self, *, tokens: Tensor) -> Tensor:
        """[batch, tokens, width] to one weight per token and expert."""
        seasonal, trend = decompose(features=tokens, kernel=self.config.kernel_size)
        scores = self.gate(self.trend(trend) + self.seasonal(seasonal)).softmax(-1)
        best = scores.topk(self.config.top_k, dim=-1).indices
        empty = torch.zeros_like(scores)
        if self.config.reference == "paper":
            return scores * empty.scatter(-1, best, 1.0)
        # official code: the mask is written along the token axis, and the weights are
        # rescaled to add up to twice the batch size over the batch.
        kept = scores * empty.scatter(1, best, 1.0)
        return kept / (kept.sum(0, keepdim=True) + 1e-4) * (2 * len(tokens))

    def forward(self, tokens: Tensor) -> Tensor:  # positional: nn.Module call.
        outputs = torch.stack([expert(tokens) for expert in self.experts], dim=-1)
        weights = self.weights(tokens=tokens).unsqueeze(-2)
        return self.fusion((weights * outputs).sum(-1))


class _ScaledExpert(nn.Module):
    """The published code's expert: a two-layer network times a trained scale."""

    def __init__(self, *, name: str, width: int) -> None:
        super().__init__()
        # official code: dropout 0.1 whatever the model's own dropout is.
        self.network = FeedForward(d_model=width, d_ff=2 * width, dropout=0.0)
        self.dropout = nn.Dropout(0.1)
        self.scale = nn.Parameter(torch.tensor([SCALES[name]]))

    def forward(self, tokens: Tensor) -> Tensor:  # positional: nn.Module call.
        return self.dropout(self.network(tokens)) * self.scale
