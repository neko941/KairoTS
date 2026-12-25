"""Predict seizure onset by fusing raw-signal and spectrogram features with a Transformer encoder.

Title: EEG-FuseFormer: A Transformer-Driven Feature Fusion Framework for Seizure Onset Prediction
Authors: Hariharan et al.
Venue: IEEE International Instrumentation and Measurement Technology Conference, 2026
DOI: 10.1109/I2MTC66907.2026.11694865
Preprint: arXiv:2606.02166v2
Code: none
ID: 2143775
Family: Model > Convolutional > Over time, Model > Convolutional > Over images, Model > Recurrent > Standard cell, Model > Transformer > Feature tokens
Tasks: Classification

The 1D-CNN-LSTM branch follows Fig. 2 on the raw window: Conv1d(18 kernels, size 7), ReLU, max-pool 5, BatchNorm.
It continues with Conv1d(128 kernels, size 5), ReLU, max-pool 7, LayerNorm, LSTM(128), LayerNorm, LSTM(64), dropout 0.3 and a dense layer.
Fig. 2 places batch normalization before the second convolution and layer normalization before each LSTM, as Section II-D states.
The LSTM is read at its last step.
The ResNet-18 branch reads the concatenated spectrogram: untrained torchvision ResNet-18 with a one-channel 7 x 7 stem and the dense layer as its classifier.
The spectrogram is each channel's STFT power, the channels concatenated along time (Fig. 1: 0-128 Hz by 18 x 5 frames).
`fft_size`, `hop_length` and `window` are not stated and must be set.
Fig. 1's 5 frames per 5 s at 256 Hz match `fft_size` 256 with a hop near 256.
Each branch's dense layer projects to 64 (Section II-D).
`branches` "fusion" concatenates the two into one 128-wide token for a 2-layer, 8-head Transformer encoder, then dense 128 -> 64 -> classes.
That single-token reading reconciles the stated 64-wide projections with the 128-wide encoder; the paper gives no token layout.
`branches` "cnn_lstm" or "resnet" is that branch alone, its dense layer giving the class scores (the paper's Table II baselines).
`parameter_groups` puts the 1D-CNN-LSTM's L2 coefficient 1e-5 on its parameters only, as Section II-D-1 states.
Needs torchvision (ResNet-18).
"""

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn

from kairots.limits import check
from kairots.models.base import Dropout, Model

PROJECTION = 64


class EEGFuseFormer(Model):
    GROUP = (
        "Convolutional > Over time",
        "Convolutional > Over images",
        "Recurrent > Standard cell",
        "Transformer > Feature tokens",
    )
    EXTRA = "signal"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config):
        name: str = "EEGFuseFormer"
        head: str = "Classification"
        input_channels: int = 18
        num_classes: int = 2
        dropout: float = 0.3
        # "fusion", "cnn_lstm" or "resnet".
        branches: Literal["fusion", "cnn_lstm", "resnet"] = "fusion"
        # STFT settings the paper leaves unstated; 0 or "" fails until set.
        fft_size: int = 0
        hop_length: int = 0
        # A torch window name, e.g. "hann" for torch.hann_window.
        window: str = ""
        transformer_layers: int = 2
        transformer_heads: int = 8
        # PyTorch's TransformerEncoderLayer default; the paper gives no width.
        feedforward: int = 2048
        cnn_lstm_weight_decay: float = 1e-5

        def __post_init__(self) -> None:
            check(self)
            if self.branches != "cnn_lstm" and not (
                self.fft_size > 0 and self.hop_length > 0 and self.window
            ):
                raise ValueError(
                    "EEGFuseFormer needs model.fft_size, hop_length and window: the paper does not state its STFT"
                )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        from torchvision.models import resnet18

        outputs = PROJECTION if config.branches == "fusion" else config.num_classes
        channels = config.input_channels
        self.cnn_lstm: nn.ModuleDict | None = None
        self.resnet: nn.Module | None = None
        if config.branches in ("fusion", "cnn_lstm"):
            self.cnn_lstm = nn.ModuleDict(
                {
                    "convolutions": nn.Sequential(
                        nn.Conv1d(channels, 18, 7),
                        nn.ReLU(),
                        nn.MaxPool1d(5),
                        nn.BatchNorm1d(18),
                        nn.Conv1d(18, 128, 5),
                        nn.ReLU(),
                        nn.MaxPool1d(7),
                    ),
                    "first_norm": nn.LayerNorm(128),
                    "first_lstm": nn.LSTM(128, 128, batch_first=True),
                    "second_norm": nn.LayerNorm(128),
                    "second_lstm": nn.LSTM(128, 64, batch_first=True),
                    "dropout": nn.Dropout(config.dropout),
                    "dense": nn.Linear(64, outputs),
                }
            )
        if config.branches in ("fusion", "resnet"):
            resnet = resnet18(weights=None)
            resnet.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
            resnet.fc = nn.Linear(512, outputs)
            self.resnet = resnet
        self.encoder: nn.Module | None = None
        if config.branches == "fusion":
            width = 2 * PROJECTION
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    width,
                    config.transformer_heads,
                    dim_feedforward=config.feedforward,
                    batch_first=True,
                ),
                config.transformer_layers,
            )
            self.classifier = nn.Sequential(
                nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, config.num_classes)
            )

    def parameter_groups(self, *, learning_rate: float) -> list[dict[str, Any]]:
        """The 1D-CNN-LSTM's L2 coefficient on its own parameters; the rest keep the optimizer's."""
        if self.cnn_lstm is None:
            return [{"params": list(self.parameters()), "lr": learning_rate}]
        inside = {id(parameter) for parameter in self.cnn_lstm.parameters()}
        rest = [p for p in self.parameters() if id(p) not in inside]
        groups = [
            {
                "params": list(self.cnn_lstm.parameters()),
                "lr": learning_rate,
                "weight_decay": self.config.cnn_lstm_weight_decay,
            }
        ]
        return groups + ([{"params": rest, "lr": learning_rate}] if rest else [])

    def spectrogram(self, *, batch_x: Tensor) -> Tensor:
        """[B, L, C] -> [B, 1, fft_size // 2 + 1, C * frames]: per-channel STFT power, channels concatenated along time."""
        config = self.config
        batch, length, channels = batch_x.shape
        window = getattr(torch, f"{config.window}_window")(
            config.fft_size, device=batch_x.device
        )
        spectrum = torch.stft(
            batch_x.float().transpose(1, 2).reshape(batch * channels, length),
            config.fft_size,
            hop_length=config.hop_length,
            window=window,
            center=False,
            return_complex=True,
        )
        power = spectrum.abs().square()
        frequencies, frames = power.shape[1:]
        power = power.view(batch, channels, frequencies, frames).permute(0, 2, 1, 3)
        return power.reshape(batch, 1, frequencies, channels * frames)

    def temporal(self, *, batch_x: Tensor) -> Tensor:
        assert self.cnn_lstm is not None
        states = self.cnn_lstm["convolutions"](batch_x.transpose(1, 2)).transpose(1, 2)
        states, _ = self.cnn_lstm["first_lstm"](self.cnn_lstm["first_norm"](states))
        states, _ = self.cnn_lstm["second_lstm"](self.cnn_lstm["second_norm"](states))
        return self.cnn_lstm["dense"](self.cnn_lstm["dropout"](states[:, -1]))

    def classification(self, *, batch_x: Tensor) -> Tensor:
        if self.resnet is None:
            return self.temporal(batch_x=batch_x)
        with torch.autocast(device_type=batch_x.device.type, enabled=False):
            image = self.spectrogram(batch_x=batch_x)
        spectral = self.resnet(image.to(batch_x.dtype))
        if self.encoder is None:
            return spectral
        token = torch.cat((self.temporal(batch_x=batch_x), spectral), dim=1)[:, None]
        return self.classifier(self.encoder(token)[:, 0])
