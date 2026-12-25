"""Detect seizures by combining recurrent and time-frequency features.

Title: Attention-Enhanced Dual-Branch ConvNeXt-BiLSTM Network for Subject-Independent EEG Seizure Detection
Authors: Chowdhury and Hossain
Venue: preprint
DOI: none
Preprint: arXiv:2609.22141v1
Code: none
ID: 3468708
Family: Model > Convolutional > Over images, Model > Recurrent > Standard cell
Tasks: Classification

The temporal branch runs a one-layer BiLSTM (`hidden` units each way) over the raw window, then four-head self-attention (MHSA) over its states.
The spectral branch turns the window into a Morlet CWT scalogram: log magnitude, clipped to its 5th-95th percentiles and scaled to [0, 1].
It is then resized to 224 x 224, Viridis-coloured and ImageNet-normalized.
An ImageNet-pretrained ConvNeXt-Tiny maps it to a 768-channel map; a squeeze-and-excitation (SE) block with reduction `se_reduction` reweights its channels.
The 768 + 128 features pass an MLP 896 -> 256 -> 128 -> 1 with ReLU and dropout; the output is the seizure logit.
It is returned as the class scores `[0, logit]`, so softmax gives the paper's sigmoid probability.
`parameter_groups` spreads learning rates geometrically from `lowest_learning_rate` at the ConvNeXt stem to the run's rate at its last stage.
Everything else trains at the run's rate.

The paper leaves these unstated, and each is a setting here.
The CWT frequencies are `cwt_frequencies` log-spaced from `minimum_frequency` to `maximum_frequency` Hz, Morlet `morlet_omega`.
The others are the time-pooling of the attended states (mean), the dropout rate and how layer-wise rates are assigned.
SE sits on the final feature map, before ConvNeXt's own pooling and norm.
`attention` "se", "mhsa" or "none" keeps only that attention, the paper's Table IV ablations.
Needs torchvision (ConvNeXt-Tiny) and matplotlib (Viridis); `pretrained` downloads the torchvision ImageNet weights.
"""

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.limits import check
from kairots.models.base import Dropout, HiddenWidth, Model

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ConvNeXtBiLSTM(Model):
    GROUP = ("Convolutional > Over images", "Recurrent > Standard cell")
    EXTRA = "signal"
    TASKS = ("Classification",)
    frequencies: Tensor
    viridis: Tensor
    mean: Tensor
    deviation: Tensor

    @dataclass(kw_only=True)
    class Config(HiddenWidth.Config, Dropout.Config):
        name: str = "ConvNeXtBiLSTM"
        head: str = "Classification"
        input_length: int = 1280
        input_channels: int = 1
        num_classes: int = 2
        hidden: int = 64
        mhsa_heads: int = 4
        se_reduction: int = 16
        dropout: float = 0.3
        sampling_hz: float = 256.0
        cwt_frequencies: int = 64
        minimum_frequency: float = 1.0
        maximum_frequency: float = 50.0
        morlet_omega: float = 6.0
        pretrained: bool = True
        lowest_learning_rate: float = 5e-8
        # "both", "se", "mhsa" or "none".
        attention: Literal["both", "se", "mhsa", "none"] = "both"

        def __post_init__(self) -> None:
            if self.num_classes != 2:
                raise ValueError("ConvNeXtBiLSTM is a binary detector: num_classes 2")
            if self.input_channels != 1:
                raise ValueError("ConvNeXtBiLSTM reads one EEG channel per sample")
            check(self)
            if not 0 < self.minimum_frequency < self.maximum_frequency:
                raise ValueError("ConvNeXtBiLSTM needs 0 < minimum < maximum frequency")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        from matplotlib import colormaps
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        width = 2 * config.hidden
        self.lstm = nn.LSTM(
            config.input_channels, config.hidden, batch_first=True, bidirectional=True
        )
        self.attention = nn.MultiheadAttention(
            width, config.mhsa_heads, batch_first=True
        )
        backbone = convnext_tiny(
            weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if config.pretrained else None
        )
        self.features = backbone.features
        # ConvNeXt's head without its classifier: LayerNorm2d then flatten.
        self.norm = backbone.classifier[0]
        channels = 768
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // config.se_reduction),
            nn.ReLU(),
            nn.Linear(channels // config.se_reduction, channels),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(channels + width, 256),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(128, 1),
        )
        frequencies = torch.logspace(
            math.log10(config.minimum_frequency),
            math.log10(config.maximum_frequency),
            config.cwt_frequencies,
        )
        self.register_buffer("frequencies", frequencies, persistent=False)
        viridis = torch.tensor(colormaps["viridis"](range(256))[:, :3])
        self.register_buffer("viridis", viridis.float(), persistent=False)
        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "deviation", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

    def parameter_groups(self, *, learning_rate: float) -> list[dict[str, Any]]:
        """ConvNeXt feature blocks from `lowest_learning_rate` (stem) to `learning_rate` (last stage)."""
        count = len(self.features)
        ratio = learning_rate / self.config.lowest_learning_rate
        groups = [
            {
                "params": list(block.parameters()),
                "lr": self.config.lowest_learning_rate * ratio ** (index / (count - 1)),
            }
            for index, block in enumerate(self.features)
        ]
        inside = {id(parameter) for group in groups for parameter in group["params"]}
        rest = [
            parameter for parameter in self.parameters() if id(parameter) not in inside
        ]
        return [*groups, {"params": rest, "lr": learning_rate}]

    def scalogram(self, *, signal: Tensor) -> Tensor:
        """Eq. 1 with a Morlet wavelet, by FFT: [B, L] -> [B, 3, 224, 224] ImageNet-normalized Viridis image."""
        length = signal.shape[-1]
        size = 2 * length
        spectrum = torch.fft.fft(signal.float(), n=size)
        omega = 2 * math.pi * torch.fft.fftfreq(size, d=1 / self.config.sampling_hz)
        scales = self.config.morlet_omega / (2 * math.pi * self.frequencies)
        argument = scales[:, None] * omega.to(signal.device)[None]
        # Analytic Morlet, its Fourier transform at a * omega, times sqrt(a) (the 1/sqrt|a| of Eq. 1 in time).
        wavelet = (
            math.pi**-0.25
            * torch.exp(-0.5 * (argument - self.config.morlet_omega) ** 2)
            * (argument > 0)
            * scales[:, None].sqrt()
        )
        coefficients = torch.fft.ifft(spectrum[:, None] * wavelet[None], dim=-1)
        magnitude = coefficients[..., :length].abs().clamp(min=1e-12).log()
        flat = magnitude.flatten(1)
        low = flat.quantile(0.05, dim=1).view(-1, 1, 1)
        high = flat.quantile(0.95, dim=1).view(-1, 1, 1)
        image = (magnitude.clamp(low, high) - low) / (high - low).clamp(min=1e-12)
        # Highest frequency at the top row.
        image = functional.interpolate(
            image.flip(1)[:, None],
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        index = (image.clamp(0, 1) * 255).round().long()
        coloured = self.viridis[index].permute(0, 3, 1, 2)
        return (coloured - self.mean) / self.deviation

    def classification(self, *, batch_x: Tensor) -> Tensor:
        states, _ = self.lstm(batch_x)
        if self.config.attention in ("both", "mhsa"):
            states, _ = self.attention(states, states, states, need_weights=False)
        temporal = states.mean(dim=1)
        with torch.autocast(device_type=batch_x.device.type, enabled=False):
            image = self.scalogram(signal=batch_x[..., 0])
        feature_map = self.features(image.to(batch_x.dtype))
        if self.config.attention in ("both", "se"):
            weights = self.excitation(feature_map.mean(dim=(2, 3)))
            feature_map = feature_map * weights[:, :, None, None]
        spectral = self.norm(functional.adaptive_avg_pool2d(feature_map, 1)).flatten(1)
        logit = self.classifier(torch.cat((spectral, temporal), dim=1))
        return torch.cat((torch.zeros_like(logit), logit), dim=1)
