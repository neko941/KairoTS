"""Detect seizures with spiking temporal and spatial attention.

Title: Spatio-Temporal Attention with Spiking Neural Networks for Seizure Detection from Electroencephalogram Signals
Authors: Liu and Xiao
Venue: International Journal of Neural Systems, 2026
DOI: 10.1142/S0129065726500449
Preprint: none
Code: none
ID: 4036665
Family: Model > Spiking
Tasks: Classification

Liu and Xiao, International Journal of Neural Systems 36(12), 2650044, 2026; doi:10.1142/S0129065726500449.

Input is a window `[B, 256, 22]`: 1 s of the paper's 22 CHB-MIT bipolar channels, band-passed to 1-40 Hz and z-scored per channel (Sec. 2.1).
Two backbones (Fig. 1), each a convolution, batch norm, max pooling and a LIF spiking layer, feed the spatial (SASNN) and temporal (TASNN) attention modules.
LIF neurons (Eqs. 2-5) integrate over the pooled time steps, fire at `threshold` and reset by subtraction.
They train through a sigmoid surrogate gradient of steepness `alpha`.
SASNN (Eqs. 10-12) averages its input over time, broadcasts it back, and gates the input with the spikes of two Linear-BN-LIF layers (reduction `reduction`).
TASNN (Eqs. 13-17) forms spiking Q, K and V per time step (Linear-BN-LIF).
Each head scales its V by the product of its Q and K, with no softmax or scale (Eq. 14).
The heads pass a LIF, a Linear-BN-LIF projection and the MLP of Fig. 2(b) (`mlp_layers` Linear-BN-LIF layers).
The two module outputs are added (Eq. 18); the classifier (Fig. 1) averages over time, then Linear, BN, LIF and Linear give the class scores.
`spatial` and `temporal` off give Table 5's variants; with both off one backbone feeds the classifier (the "SNN" row).

The paper's `V_t = tau V_{t-1} + H_t` (Eq. 2) diverges for its `tau = 2.0`.
Its Table 2 reading of `tau` (1.0 has no memory, larger keeps more) is the usual LIF `V_t = V_{t-1} + (H_t - V_{t-1}) / tau`, used here.
Unstated, set here so the model has the paper's 10.6 K parameters: the convolutions keep the 22 channels (kernel 5, "same" padding).
The max pool halves time.
SASNN reduction is 2, with a 64-unit classifier layer (the 64-dimensional t-SNE features) and biases on every linear and convolution layer.
The MLP has the two layers of Fig. 2(b) (Eq. 17 shows one layer).
Also unstated: two attention heads, the classifier LIF as one step from rest, and PyTorch default initialization.
"""

from dataclasses import dataclass
from typing import Annotated, Any

import torch
from torch import Tensor, nn

from kairots.limits import Range, check
from kairots.models.base import Model


class STASNN(Model):
    GROUP = "Spiking"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "STASNN"
        head: str = "Classification"
        input_length: int = 256
        input_channels: int = 22
        num_classes: int = 2
        kernel: int = 5
        pool: int = 2
        threshold: float = 1.0
        tau: Annotated[float, Range(low=1)] = 2.0
        alpha: float = 2.0
        reduction: int = 2
        heads: int = 2
        mlp_layers: int = 2
        classifier_width: int = 64
        spatial: bool = True
        temporal: bool = True

        def __post_init__(self) -> None:
            channels = self.input_channels
            if channels % self.reduction or channels % self.heads:
                raise ValueError(
                    "STASNN input_channels must divide by reduction and heads"
                )
            check(self)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        channels = config.input_channels
        branches = int(config.spatial) + int(config.temporal)
        self.backbones = nn.ModuleList(
            _Backbone(config=config) for _ in range(max(branches, 1))
        )
        self.spatial = (
            _Spatial(config=config, width=channels // config.reduction)
            if config.spatial
            else None
        )
        self.temporal = _Temporal(config=config) if config.temporal else None
        self.hidden = nn.Linear(channels, config.classifier_width)
        self.norm = nn.BatchNorm1d(config.classifier_width)
        self.fire = _LIF(config=config)
        self.output = nn.Linear(config.classifier_width, config.num_classes)

    def classification(self, *, batch_x: Tensor) -> Tensor:
        values = batch_x.transpose(1, 2)
        features = [backbone(values) for backbone in self.backbones]
        fused = features[0]
        if self.spatial is not None and self.temporal is not None:
            fused = self.spatial(features[0]) + self.temporal(features[1])
        elif self.spatial is not None:
            fused = self.spatial(fused)
        elif self.temporal is not None:
            fused = self.temporal(fused)
        hidden = self.norm(self.hidden(fused.mean(dim=2)))
        return self.output(self.fire(hidden[:, :, None])[:, :, 0])


class _Spike(torch.autograd.Function):
    """Heaviside forward, sigmoid-derivative surrogate backward (Eq. 5)."""

    @staticmethod
    def forward(ctx: Any, gap: Tensor, alpha: float) -> Tensor:  # positional: autograd
        ctx.save_for_backward(gap)
        ctx.alpha = alpha
        return (gap >= 0).to(gap.dtype)

    @staticmethod
    def backward(ctx: Any, *grads: Tensor) -> tuple[Tensor, None]:  # positional: torch
        (grad,) = grads
        (gap,) = ctx.saved_tensors
        sigmoid = torch.sigmoid(ctx.alpha * gap)
        return grad * ctx.alpha * sigmoid * (1 - sigmoid), None


class _LIF(nn.Module):
    """Multi-step LIF over the last axis of `[B, C, T]`, soft reset (Eqs. 2-4)."""

    def __init__(self, *, config: STASNN.Config) -> None:
        super().__init__()
        self.threshold = config.threshold
        self.tau = config.tau
        self.alpha = config.alpha

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        potential = torch.zeros_like(values[..., 0])
        spikes = []
        for step in range(values.shape[-1]):
            potential = potential + (values[..., step] - potential) / self.tau
            spike = _Spike.apply(potential - self.threshold, self.alpha)
            potential = potential - spike * self.threshold
            spikes.append(spike)
        return torch.stack(spikes, dim=-1)


class _Layer(nn.Module):
    """Linear per time step, batch norm and LIF on `[B, C, T]`."""

    def __init__(self, *, config: STASNN.Config, width: int, out: int) -> None:
        super().__init__()
        self.linear = nn.Linear(width, out)
        self.norm = nn.BatchNorm1d(out)
        self.fire = _LIF(config=config)

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        mixed = self.linear(values.transpose(1, 2)).transpose(1, 2)
        return self.fire(self.norm(mixed))


class _Backbone(nn.Module):
    def __init__(self, *, config: STASNN.Config) -> None:
        super().__init__()
        channels = config.input_channels
        self.body = nn.Sequential(
            nn.Conv1d(channels, channels, config.kernel, padding="same"),
            nn.BatchNorm1d(channels),
            nn.MaxPool1d(config.pool),
            _LIF(config=config),
        )

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        return self.body(values)


class _Spatial(nn.Module):
    """SASNN: gate the input with spikes of its time-averaged channels (Eqs. 10-12)."""

    def __init__(self, *, config: STASNN.Config, width: int) -> None:
        super().__init__()
        channels = config.input_channels
        self.squeeze = _Layer(config=config, width=channels, out=width)
        self.excite = _Layer(config=config, width=width, out=channels)

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        summary = values.mean(dim=2, keepdim=True).expand_as(values)
        return values * self.excite(self.squeeze(summary))


class _Temporal(nn.Module):
    """TASNN: per-step spiking attention, projection and MLP (Eqs. 13-17)."""

    def __init__(self, *, config: STASNN.Config) -> None:
        super().__init__()
        channels = config.input_channels
        self.heads = config.heads
        self.query = _Layer(config=config, width=channels, out=channels)
        self.key = _Layer(config=config, width=channels, out=channels)
        self.value = _Layer(config=config, width=channels, out=channels)
        self.attention_fire = _LIF(config=config)
        self.projection = _Layer(config=config, width=channels, out=channels)
        self.mlp = nn.Sequential(
            *(
                _Layer(config=config, width=channels, out=channels)
                for _ in range(config.mlp_layers)
            )
        )

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        batch, channels, steps = values.shape
        shape = (batch, self.heads, channels // self.heads, steps)
        query = self.query(values).reshape(shape)
        key = self.key(values).reshape(shape)
        value = self.value(values).reshape(shape)
        attended = (query * key).sum(dim=2, keepdim=True) * value
        attended = self.attention_fire(attended.reshape(batch, channels, steps))
        return self.mlp(self.projection(attended))
