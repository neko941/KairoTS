"""Forecast time series with channel-independent patched RWKV-5 blocks.

Title: RWKV-TS: Beyond Traditional Recurrent Neural Network for Time Series Tasks
Authors: Hou and Yu
Venue: preprint
DOI: none
Preprint: arXiv:2401.09093v1
Code: https://github.com/howard-hou/RWKV-TS/tree/33ff202fe6574af8cf81edc68c8db6250e5e71fe
ID: 412
Family: Model > Recurrent
Tasks: Forecasting
Time complexity: L
Memory complexity: L
Test steps: 1

Each channel uses non-affine `RevIN`, right-pads by `stride`, unfolds `patch_length` patches, and projects to `d_model`.
`reference="code"` matches the official RWKV-5 implementation with Pre-LN blocks, scalar per-head decay and bonus, and chunked WKV-5.
The `code` mode uses `3 * d_model` width in channel mixing.
`reference="paper"` uses Post-LN blocks with per-channel decay and bonus inside each head via a recurrent matrix-state scan.
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.RevIN import RevIN
from kairots.models.base import Dropout, EncoderDepth, Model


class RWKVTS(Model):
    GROUP = "Recurrent"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config, EncoderDepth.Config):
        """Vaswani et al.: d_model RWKV block embedding width."""

        name: str = "RWKVTS"
        head: str = "Forecasting"
        input_length: int = 336
        output_length: int = 96
        input_channels: int = 7
        d_model: int = 128
        heads: int = 2
        encoder_layers: int = 2
        patch_length: int = 16
        stride: int = 8
        dropout: float = 0.0
        bias: bool = True
        reference: Literal["code", "paper"] = "code"

        def __post_init__(self) -> None:
            if (
                min(
                    self.input_length,
                    self.output_length,
                    self.input_channels,
                    self.d_model,
                    self.patch_length,
                    self.stride,
                )
                < 1
            ):
                raise ValueError(
                    "RWKVTS lengths, channels, patch settings, and width must be positive"
                )
            if self.input_length < self.patch_length:
                raise ValueError("RWKVTS input_length must be at least patch_length")
            if self.encoder_layers < 2 or self.heads < 2:
                raise ValueError("RWKVTS requires encoder_layers >= 2 and heads >= 2")
            if self.d_model % self.heads:
                raise ValueError("RWKVTS d_model must divide evenly by heads")
            if not 0.0 <= self.dropout < 1.0:
                raise ValueError("RWKVTS dropout must lie in [0, 1)")
            if self.reference not in ("code", "paper"):
                raise ValueError("RWKVTS reference must be code or paper")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: RWKVTS.Config = config
        self.patch_count = (
            config.input_length - config.patch_length
        ) // config.stride + 2
        self.revin = RevIN(
            input_channels=config.input_channels,
            epsilon=1e-5,
            affine=False,
            detach_scale=True,
            subtract_last=False,
        )
        self.patch_padding = nn.ReplicationPad1d((0, config.stride))
        self.input_projection = nn.Linear(config.patch_length, config.d_model)
        self.blocks = nn.ModuleList(
            _Block(config=config, layer_index=layer_index)
            for layer_index in range(config.encoder_layers)
        )
        self.head = _Forecasting(
            d_model=config.d_model,
            patch_count=self.patch_count,
            output_length=config.output_length,
        )

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        if batch_x.ndim != 3 or tuple(batch_x.shape[1:]) != (
            config.input_length,
            config.input_channels,
        ):
            raise ValueError(
                f"RWKVTS expects [batch, {config.input_length}, {config.input_channels}]"
            )
        batch_size, _, channels = batch_x.shape
        normalized = self.revin(features=batch_x, mode="norm")
        padded = self.patch_padding(normalized.permute(0, 2, 1))
        patches = padded.unfold(
            dimension=-1, size=config.patch_length, step=config.stride
        ).reshape(batch_size * channels, self.patch_count, config.patch_length)
        features = self.input_projection(patches)
        for block in self.blocks:
            features = block(features=features)
        forecast = (
            self.head(features=features)
            .reshape(batch_size, channels, config.output_length)
            .permute(0, 2, 1)
        )
        return self.revin(features=forecast, mode="denorm")


class _LayerNorm(nn.Module):
    """LayerNorm with optional bias."""

    def __init__(self, *, width: int, bias: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width)) if bias else None

    def forward(self, *, features: Tensor) -> Tensor:
        return functional.layer_norm(
            features, self.weight.shape, self.weight, self.bias, 1e-5
        )


class _TimeMixing(nn.Module):
    """RWKV-5 time-mixing sub-block with chunked parallel (code) or per-channel recurrent (paper) WKV."""

    def __init__(self, *, config: RWKVTS.Config, layer_index: int) -> None:
        super().__init__()
        self.heads = config.heads
        self.head_width = config.d_model // config.heads
        self.reference = config.reference
        with torch.no_grad():
            ratio_0_to_1 = layer_index / (config.encoder_layers - 1)
            ratio_1_to_almost0 = 1.0 - (layer_index / config.encoder_layers)
            ramp = (
                torch.arange(config.d_model, dtype=torch.float32).view(
                    1, 1, config.d_model
                )
                / config.d_model
            )
            self.time_mix_key = nn.Parameter(1.0 - torch.pow(ramp, ratio_1_to_almost0))
            self.time_mix_value = nn.Parameter(
                1.0 - (torch.pow(ramp, ratio_1_to_almost0) + 0.3 * ratio_0_to_1)
            )
            self.time_mix_receptance = nn.Parameter(
                1.0 - torch.pow(ramp, 0.5 * ratio_1_to_almost0)
            )
            self.time_mix_gate = nn.Parameter(
                1.0 - torch.pow(ramp, 0.5 * ratio_1_to_almost0)
            )
            head_ramp = torch.arange(self.heads, dtype=torch.float32) / (self.heads - 1)
            decay_speed = -6.0 + 5.0 * torch.pow(head_ramp, 0.7 + 1.3 * ratio_0_to_1)
            bonus_init = ratio_0_to_1 * (1.0 - head_ramp)
            if config.reference == "paper":
                self.time_decay = nn.Parameter(
                    decay_speed.unsqueeze(-1).repeat(1, self.head_width)
                )
                self.time_first = nn.Parameter(
                    bonus_init.unsqueeze(-1).repeat(1, self.head_width)
                )
            else:
                self.time_decay = nn.Parameter(decay_speed.unsqueeze(-1))
                self.time_first = nn.Parameter(bonus_init.unsqueeze(-1))

        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
        self.receptance = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.key = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.value = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.gate = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.output = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.group_norm = nn.GroupNorm(config.heads, config.d_model, eps=64e-5)
        self.dropout = nn.Dropout(p=config.dropout)

    def forward(self, *, features: Tensor) -> Tensor:
        batch_size, steps, width = features.shape
        shifted = self.time_shift(features) - features
        shifted_key = features + shifted * self.time_mix_key
        shifted_value = features + shifted * self.time_mix_value
        shifted_receptance = features + shifted * self.time_mix_receptance
        shifted_gate = features + shifted * self.time_mix_gate

        receptance_values = (
            self.receptance(shifted_receptance)
            .view(batch_size, steps, self.heads, self.head_width)
            .transpose(1, 2)
        )
        key_values = (
            self.key(shifted_key)
            .view(batch_size, steps, self.heads, self.head_width)
            .transpose(1, 2)
        )
        value_values = (
            self.value(shifted_value)
            .view(batch_size, steps, self.heads, self.head_width)
            .transpose(1, 2)
        )
        gate_values = functional.silu(self.gate(shifted_gate))

        if self.reference == "paper":
            mixed = self._recurrent_wkv(
                receptance=receptance_values,
                key=key_values,
                value=value_values,
            )
        else:
            mixed = self._chunked_wkv(
                receptance=receptance_values,
                key=key_values.transpose(-2, -1),
                value=value_values,
                steps=steps,
            )

        mixed = mixed.transpose(1, 2).contiguous().view(batch_size * steps, width)
        mixed = self.group_norm(mixed).view(batch_size, steps, width) * gate_values
        return self.dropout(self.output(mixed))

    def _chunked_wkv(
        self, *, receptance: Tensor, key: Tensor, value: Tensor, steps: int
    ) -> Tensor:
        batch_size, heads, _, head_width = receptance.shape
        chunk_size = 256 if steps % 256 == 0 else (128 if steps % 128 == 0 else steps)
        decay = torch.exp(-torch.exp(self.time_decay.float()))
        bonus = self.time_first.float()
        chunk_decay = (
            decay.pow(chunk_size).view(1, heads, 1, 1).to(dtype=receptance.dtype)
        )
        indices = (
            torch.arange(chunk_size - 1, -1, -1, device=receptance.device)
            .unsqueeze(0)
            .repeat(heads, 1)
        )
        powers = decay.repeat(1, chunk_size).pow(indices)
        key_decay = powers.view(1, heads, 1, chunk_size).to(dtype=receptance.dtype)
        state_decay = (
            powers.view(1, heads, 1, chunk_size)
            .transpose(-2, -1)
            .flip(2)
            .to(dtype=receptance.dtype)
        )
        padded = functional.pad(
            torch.cat((powers[:, 1:], bonus), dim=1), (0, chunk_size)
        )
        decay_matrix = (
            torch.tile(padded, [chunk_size])[:, :-chunk_size]
            .view(-1, chunk_size, 2 * chunk_size - 1)[:, :, chunk_size - 1 :]
            .view(1, heads, chunk_size, chunk_size)
            .to(dtype=receptance.dtype)
        )

        state = torch.zeros(
            batch_size,
            heads,
            head_width,
            head_width,
            device=receptance.device,
            dtype=receptance.dtype,
        )
        chunks = []
        for chunk_start in range(0, steps, chunk_size):
            chunk_end = chunk_start + chunk_size
            chunk_r = receptance[:, :, chunk_start:chunk_end, :]
            chunk_k = key[:, :, :, chunk_start:chunk_end]
            chunk_v = value[:, :, chunk_start:chunk_end, :]
            chunks.append(
                ((chunk_r @ chunk_k) * decay_matrix) @ chunk_v
                + (chunk_r @ state) * state_decay
            )
            state = chunk_decay * state + (chunk_k * key_decay) @ chunk_v
        return torch.cat(chunks, dim=2)

    def _recurrent_wkv(
        self, *, receptance: Tensor, key: Tensor, value: Tensor
    ) -> Tensor:
        batch_size, heads, steps, head_width = receptance.shape
        decay = torch.exp(-torch.exp(self.time_decay.float())).to(
            dtype=receptance.dtype
        )
        bonus = self.time_first.float().to(dtype=receptance.dtype)
        decay_column = decay.view(1, heads, head_width, 1)
        bonus_column = bonus.view(1, heads, head_width, 1)
        state = torch.zeros(
            batch_size,
            heads,
            head_width,
            head_width,
            device=receptance.device,
            dtype=receptance.dtype,
        )
        outputs = []
        for step_index in range(steps):
            step_r = receptance[:, :, step_index, :]
            step_k = key[:, :, step_index, :]
            step_v = value[:, :, step_index, :]
            outer = step_k.unsqueeze(-1) * step_v.unsqueeze(-2)
            wkv_step = state + bonus_column * outer
            outputs.append(torch.einsum("bha,bhac->bhc", step_r, wkv_step))
            state = decay_column * state + outer
        return torch.stack(outputs, dim=2)


class _ChannelMixing(nn.Module):
    """RWKV-5 channel-mixing sub-block with squared ReLU and sigmoid receptance gating."""

    def __init__(self, *, config: RWKVTS.Config, layer_index: int) -> None:
        super().__init__()
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
        with torch.no_grad():
            ratio_1_to_almost0 = 1.0 - (layer_index / config.encoder_layers)
            ramp = (
                torch.arange(config.d_model, dtype=torch.float32).view(
                    1, 1, config.d_model
                )
                / config.d_model
            )
            self.time_mix_key = nn.Parameter(1.0 - torch.pow(ramp, ratio_1_to_almost0))
            self.time_mix_receptance = nn.Parameter(
                1.0 - torch.pow(ramp, ratio_1_to_almost0)
            )
        self.key = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.value = nn.Linear(3 * config.d_model, config.d_model, bias=config.bias)
        self.receptance = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(p=config.dropout)

    def forward(self, *, features: Tensor) -> Tensor:
        shifted = self.time_shift(features) - features
        shifted_key = features + shifted * self.time_mix_key
        shifted_receptance = features + shifted * self.time_mix_receptance
        hidden = torch.relu(self.key(shifted_key)) ** 2
        gated = torch.sigmoid(self.receptance(shifted_receptance)) * self.value(hidden)
        return self.dropout(gated)


class _Block(nn.Module):
    """One RWKV-5 block with Pre-LN (code) or Post-LN (paper) residual layout."""

    def __init__(self, *, config: RWKVTS.Config, layer_index: int) -> None:
        super().__init__()
        self.reference = config.reference
        self.time_norm = _LayerNorm(width=config.d_model, bias=config.bias)
        self.time_mixing = _TimeMixing(config=config, layer_index=layer_index)
        self.channel_norm = _LayerNorm(width=config.d_model, bias=config.bias)
        self.channel_mixing = _ChannelMixing(config=config, layer_index=layer_index)

    def forward(self, *, features: Tensor) -> Tensor:
        if self.reference == "paper":
            features = self.time_norm(
                features=features + self.time_mixing(features=features)
            )
            return self.channel_norm(
                features=features + self.channel_mixing(features=features)
            )
        features = features + self.time_mixing(
            features=self.time_norm(features=features)
        )
        return features + self.channel_mixing(
            features=self.channel_norm(features=features)
        )


class _Forecasting(nn.Module):
    """Linear projection from flattened RWKV tokens `[d_model * patch_count]` to `[output_length]`."""

    def __init__(self, *, d_model: int, patch_count: int, output_length: int) -> None:
        super().__init__()
        self.projection = nn.Linear(d_model * patch_count, output_length)

    def forward(self, *, features: Tensor) -> Tensor:
        return self.projection(features.reshape(features.shape[0], -1))
