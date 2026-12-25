"""Cluster time patterns and channels, then forecast each channel.

Title: DUET: Dual Clustering Enhanced Multivariate Time Series Forecasting
Authors: Qiu et al.
Venue: ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 2025
DOI: none
Preprint: arXiv:2412.10859v3
Code: https://github.com/decisionintelligence/DUET/tree/dcc6e6780a9138731b64b9b5398a94a1d97033f0
ID: 565
Family: Model > Clustering
Tasks: Forecasting

The paper is published, so the defaults follow it; the official code (MIT) fills what the paper does not name.
Nothing is copied from the code.

Paper to code:

- RevIN normalizes each window and channel and restores the scale of the forecast.
- Temporal clustering: `_Router` maps a window to one mean and one scale per extractor, and the top `experts_per_window` of `experts` are kept.
  Each `_PatternExtractor` splits the window into trend and seasonal parts and maps both to `d_model`; the kept outputs are summed with the gate weights.
- Channel clustering: `_ChannelMask` samples a binary mask from a learned Mahalanobis distance between the channels' amplitude spectra.
- Fusion: `encoder_layers` of masked attention over the channels, then a linear head.
- `channel_strategy` gives two ablations: `full` attends without the mask ("Full Attention") and `independent` has no attention between channels ("w/o CCM").
- `distance_domain: "time"` compares the series instead of their spectra ("Tem-Info"), and `distance: "euclidean"` fixes the metric to the identity.

Differences between paper and official code, chosen by `form`:

- `paper`: the router and the channel mask read the normalized window, and W^H multiplies the routing logits at all times.
- `official`: both read the raw window, and W^H acts in training only.
  The published results come from this form, so the reproduction configs use it.

From the official code only:

- The load-balancing loss of the router, exposed in training as `additional_loss` and added by the Gradient learner with weight `load_balancing_weight`.
- Noise in training only, 1e-2 added to its scale, extractor weights starting at 1 / `input_length`, and a probability of 0.99 where the paper has 1.
- `channel_independent: false`, which routes each window once from its channel mean; the paper routes every channel.

Not included, because neither paper nor code defines them: the "w/o TCM" ablation and the cosine, DTW and random masks of the distance comparison.
"""

import math
from dataclasses import dataclass
from typing import Annotated, Literal

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from kairots.layers.FeedForward import FeedForward
from kairots.layers.RevIN import RevIN
from kairots.layers.SeriesDecomposition import decompose
from kairots.limits import Range, check
from kairots.models.base import Dropout, EmbeddingDimensions, EncoderDepth, Model


class DUET(Model):
    GROUP = "Clustering"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EmbeddingDimensions.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model and d_ff; DUET: experts and channel transformer."""

        name: str = "DUET"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 96
        output_length: Annotated[int, Range(low=1)] = 96
        input_channels: Annotated[int, Range(low=1)] = 7
        d_model: Annotated[int, Range(low=1)] = 512
        d_ff: Annotated[int, Range(low=1)] = 2048
        encoder_layers: Annotated[int, Range(low=1)] = 2
        attention_heads: Annotated[int, Range(low=1)] = 8
        dropout: float = 0.2
        head_dropout: float = 0.2
        hidden_width: Annotated[int, Range(low=1)] = 256
        experts: Annotated[int, Range(low=1)] = 4
        experts_per_window: Annotated[int, Range(low=1)] = 1
        noisy_gating: bool = True
        load_balancing_weight: Annotated[float, Range(low=0)] = 1.0
        channel_independent: bool = True
        form: Literal["paper", "official"] = "paper"
        channel_strategy: Literal["clustered", "full", "independent"] = "clustered"
        distance: Literal["mahalanobis", "euclidean"] = "mahalanobis"
        distance_domain: Literal["frequency", "time"] = "frequency"
        moving_average: Annotated[int, Range(low=1)] = 25
        activation: Literal["gelu", "relu"] = "gelu"

        def __post_init__(self) -> None:
            check(self)
            if self.d_model % self.attention_heads:
                raise ValueError("DUET d_model must divide by attention_heads")
            if self.experts_per_window > self.experts:
                raise ValueError("DUET experts_per_window exceeds experts")
            if self.moving_average % 2 == 0:
                raise ValueError("DUET moving_average must be odd")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.revin = RevIN(input_channels=config.input_channels, affine=True)
        self.experts = nn.ModuleList(
            _PatternExtractor(config=config) for _ in range(config.experts)
        )
        self.router = _Router(config=config)
        self.noise_router = _Router(config=config)
        self.expert_mixing = nn.Parameter(torch.eye(config.experts))
        attends = config.channel_strategy != "independent" and config.input_channels > 1
        self.mask_generator = (
            _ChannelMask(config=config)
            if attends and config.channel_strategy == "clustered"
            else None
        )
        self.encoder = nn.ModuleList(
            _ChannelLayer(config=config)
            for _ in range(config.encoder_layers if attends else 0)
        )
        self.encoder_norm = nn.LayerNorm(config.d_model) if attends else None
        self.head = nn.Sequential(
            nn.Linear(config.d_model, config.output_length),
            nn.Dropout(config.head_dropout),
        )
        self.additional_loss: Tensor | None = None

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        batch, length, channels = batch_x.shape
        normalized = self.revin(features=batch_x, mode="norm")
        clustered = batch_x if config.form == "official" else normalized
        if config.channel_independent:
            windows = clustered.transpose(1, 2).reshape(batch * channels, length)
        else:
            windows = clustered.mean(dim=-1)
        gates, load = self._gates(windows=windows)
        self.additional_loss = None
        if self.training:
            self.additional_loss = config.load_balancing_weight * (
                _variation(values=gates.sum(dim=0)) + _variation(values=load)
            )
        expert_inputs = normalized.transpose(1, 2)
        gate_shape = (
            (batch, channels, 1) if config.channel_independent else (batch, 1, 1)
        )
        weighted = [
            gates[:, expert].reshape(gate_shape)
            * self.experts[expert](windows=expert_inputs)
            for expert in range(config.experts)
        ]
        features = weighted[0]
        for part in weighted[1:]:
            features = features + part
        if self.encoder_norm is not None:
            mask = (
                features.new_ones(1, 1, channels, channels)
                if self.mask_generator is None
                else self.mask_generator(batch_x=clustered)
            )
            for layer in self.encoder:
                features = layer(features=features, mask=mask)
            features = self.encoder_norm(features)
        output = self.head(features).transpose(1, 2)
        return self.revin(features=output, mode="denorm")

    def _gates(self, *, windows: Tensor) -> tuple[Tensor, Tensor]:
        config = self.config
        clean = self.router(windows=windows)
        noise_scale = None
        if config.noisy_gating and self.training:
            noise_scale = functional.softplus(self.noise_router(windows=windows))
            noise_scale = noise_scale + 1e-2
            noisy = clean + torch.randn_like(clean) * noise_scale
            logits = noisy @ self.expert_mixing
        else:
            noisy = clean
            logits = clean if config.form == "official" else clean @ self.expert_mixing
        probabilities = torch.softmax(logits, dim=-1)
        top_values, top_indices = probabilities.topk(
            min(config.experts_per_window + 1, config.experts), dim=-1
        )
        chosen = top_values[:, : config.experts_per_window]
        chosen = chosen / (chosen.sum(dim=-1, keepdim=True) + 1e-6)
        gates = torch.zeros_like(probabilities).scatter(
            1, top_indices[:, : config.experts_per_window], chosen
        )
        if noise_scale is not None and config.experts_per_window < config.experts:
            load = _probabilities_in_top(
                clean=clean,
                noisy=noisy,
                noise_scale=noise_scale,
                top_values=top_values,
                chosen_count=config.experts_per_window,
            ).sum(dim=0)
        else:
            load = (gates > 0).sum(dim=0).to(gates.dtype)
        return gates, load


class _PatternExtractor(nn.Module):
    """Trend and seasonal linear maps from one window to `d_model`, per channel."""

    def __init__(self, *, config: DUET.Config) -> None:
        super().__init__()
        self.config = config
        self.seasonal = nn.Linear(config.input_length, config.d_model)
        self.trend = nn.Linear(config.input_length, config.d_model)
        for linear in (self.seasonal, self.trend):
            linear.weight = nn.Parameter(
                torch.ones(config.d_model, config.input_length) / config.input_length
            )

    def forward(self, *, windows: Tensor) -> Tensor:
        # windows: [batch, channels, input_length]
        seasonal, trend = decompose(
            features=windows.transpose(1, 2), kernel=self.config.moving_average
        )
        return self.seasonal(seasonal.transpose(1, 2)) + self.trend(
            trend.transpose(1, 2)
        )


class _Router(nn.Module):
    """Distribution router encoder: window to one logit per expert."""

    def __init__(self, *, config: DUET.Config) -> None:
        super().__init__()
        self.distribution_fit = nn.Sequential(
            nn.Linear(config.input_length, config.hidden_width, bias=False),
            nn.ReLU(),
            nn.Linear(config.hidden_width, config.experts, bias=False),
        )

    def forward(self, *, windows: Tensor) -> Tensor:
        return self.distribution_fit(windows)


class _ChannelMask(nn.Module):
    """Sampled channel mask from a distance between channel spectra or series."""

    def __init__(self, *, config: DUET.Config) -> None:
        super().__init__()
        self.frequency = config.distance_domain == "frequency"
        width = config.input_length // 2 + 1 if self.frequency else config.input_length
        self.metric = (
            nn.Parameter(torch.randn(width, width))
            if config.distance == "mahalanobis"
            else None
        )

    def forward(self, *, batch_x: Tensor) -> Tensor:
        series = batch_x.transpose(1, 2)
        if self.frequency:
            series = torch.abs(torch.fft.rfft(series, dim=-1))
        projected = series.unsqueeze(2) - series.unsqueeze(1)
        if self.metric is not None:
            projected = torch.einsum("dk,bxck->bxcd", self.metric, projected)
        distance = torch.einsum("bxcd,bxcd->bxc", projected, projected)
        closeness = 1 / (distance + 1e-10)
        channels = closeness.shape[-1]
        off_diagonal = 1 - torch.eye(
            channels, device=closeness.device, dtype=closeness.dtype
        )
        closeness = closeness * off_diagonal
        peak = closeness.max(dim=-1, keepdim=True).values.detach()
        probability = closeness / peak
        probability = (
            probability * off_diagonal
            + torch.eye(channels, device=closeness.device, dtype=closeness.dtype)
        ) * 0.99
        flat = probability.reshape(-1, 1)
        logits = torch.cat(
            [torch.log(flat / (1 - flat)), torch.log((1 - flat) / flat)], dim=-1
        )
        sample = functional.gumbel_softmax(logits, hard=True)[:, 0]
        return sample.reshape(probability.shape).unsqueeze(1)


class _ChannelLayer(nn.Module):
    """Masked channel attention with a convolutional feed-forward, as the official encoder layer."""

    def __init__(self, *, config: DUET.Config) -> None:
        super().__init__()
        self.attention = _Attention(config=config)
        self.feedforward = FeedForward(
            d_model=config.d_model,
            d_ff=config.d_ff,
            dropout=config.dropout,
            activation=config.activation,
            convolution=True,
        )
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.feedforward_norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, *, features: Tensor, mask: Tensor) -> Tensor:
        attended = self.attention(features=features, mask=mask)
        features = self.attention_norm(features + self.dropout(attended))
        return self.feedforward_norm(features + self.feedforward(features))


class _Attention(nn.Module):
    def __init__(self, *, config: DUET.Config) -> None:
        super().__init__()
        self.heads = config.attention_heads
        self.query = nn.Linear(config.d_model, config.d_model)
        self.key = nn.Linear(config.d_model, config.d_model)
        self.value = nn.Linear(config.d_model, config.d_model)
        self.output = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, *, features: Tensor, mask: Tensor) -> Tensor:
        batch, channels, width = features.shape
        split = (batch, channels, self.heads, width // self.heads)
        query = self.query(features).view(split).transpose(1, 2)
        key = self.key(features).view(split).transpose(1, 2)
        value = self.value(features).view(split).transpose(1, 2)
        scores = query @ key.transpose(-1, -2)
        large_negative = -math.log(1e10)
        scores = scores * mask + torch.where(mask == 0, large_negative, 0.0)
        weights = self.dropout(
            torch.softmax(scores / math.sqrt(width // self.heads), dim=-1)
        )
        attended = (weights @ value).transpose(1, 2).reshape(batch, channels, width)
        return self.output(attended)


def _variation(*, values: Tensor) -> Tensor:
    if values.shape[0] == 1:
        return torch.zeros((), device=values.device, dtype=values.dtype)
    return values.float().var() / (values.float().mean() ** 2 + 1e-10)


def _probabilities_in_top(
    *,
    clean: Tensor,
    noisy: Tensor,
    noise_scale: Tensor,
    top_values: Tensor,
    chosen_count: int,
) -> Tensor:
    batch, width = top_values.shape
    flat = top_values.flatten()
    rows = torch.arange(batch, device=clean.device)
    threshold_in = flat[rows * width + chosen_count].unsqueeze(1)
    threshold_out = flat[rows * width + chosen_count - 1].unsqueeze(1)
    normal = torch.distributions.Normal(0.0, 1.0)
    probability_in = normal.cdf((clean - threshold_in) / noise_scale)
    probability_out = normal.cdf((clean - threshold_out) / noise_scale)
    return torch.where(noisy > threshold_in, probability_in, probability_out)
