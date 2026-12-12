"""Predict seizures from time-frequency features with convolution and attention.

Title: EEG-Based Epileptic Seizure Prediction and Classification Using a Hybrid Deep Learning Model Combining 3D-CNN and Transformer Networks
Authors: Jamaoui et al.
Venue: Circuits, Systems, and Signal Processing, 2026
DOI: 10.1007/s00034-026-03651-x
Preprint: none
Code: none
ID: 710664
Family: Model > Convolutional, Model > Transformer
Tasks: Classification

Input is a raw 1 s window `[B, 256, 18]` of the 18 CHB-MIT bipolar channels.
Each channel's STFT (Hamming window of 64 samples, 50% overlap, 33 frequency bins, 7 frames) is squared, log-scaled and z-scored.
This is per channel (Sec. 3.2, Eqs. 1-2).
The serial model (Table 5) reads the `[channels, frequencies, frames]` volume with three 3x3x3 convolutions.
They have 16, 32 and 64 filters and padding 1, each with batch norm and ReLU.
A 2x2x2 max pool follows the first and the third, then dropout 0.3.
Each remaining frame's features are flattened and projected to 64; a learnable positional encoding is added.
A post-norm Transformer encoder follows (Fig. 3; 3 layers, 8 heads, ReLU feed-forward of 128, dropout 0.3).
The last frame's embedding (Eq. 13) passes dropout 0.3 and a dense layer of 2 units with ReLU, the Table 5 classifier.
`architecture` selects Fig. 7's other configurations (Sec. 3.3).
"cnn" sends the projected CNN features straight to the classifier.
"transformer" projects each STFT frame (all channels and frequencies) to 64 for the encoder, with `transformer_layers` 2 per the text.
"parallel" runs both branches and mixes their 64-dimensional outputs with a learned sigmoid gate.

The paper says GELU for the convolutions and the feed-forward network (Sec. 3.1, Eq. 11) but ReLU in Table 5 and Fig. 2; Table 5 is used.
Table 5's pooling leaves one frame, so the encoder sees a sequence of length 1.
Unstated, set here: the STFT has no edge padding (7 frames), the log adds 1e-10, and the gate is one linear layer on the concatenated branch outputs.
The positional encoding starts at zero, and layers use PyTorch default initialization.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from kairots.models.base import Dropout, Model


class CNN3DTransformer(Model):
    GROUP = ("Convolutional", "Transformer")
    hamming: Tensor
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config):
        name: str = "CNN3DTransformer"
        head: str = "Classification"
        input_length: int = 256
        input_channels: int = 18
        num_classes: int = 2
        # "serial", "cnn", "transformer" or "parallel" (Fig. 7).
        architecture: str = "serial"
        window: int = 64
        hop: int = 32
        filters: tuple[int, ...] = (16, 32, 64)
        embedding: int = 64
        transformer_layers: int = 3
        heads: int = 8
        feedforward: int = 128
        dropout: float = 0.3
        # Table 5's ReLU on the two output units.
        output_relu: bool = True

        def __post_init__(self) -> None:
            if self.architecture not in ("serial", "cnn", "transformer", "parallel"):
                raise ValueError(
                    "CNN3DTransformer architecture is serial, cnn, transformer or parallel"
                )
            if len(self.filters) != 3:
                raise ValueError("CNN3DTransformer has three convolutions")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.register_buffer(
            "hamming", torch.hamming_window(config.window), persistent=False
        )
        frequencies = config.window // 2 + 1
        frames = (config.input_length - config.window) // config.hop + 1
        architecture = config.architecture
        if architecture != "transformer":
            first, second, third = config.filters
            self.cnn = nn.Sequential(
                *_block(width=1, out=first),
                nn.MaxPool3d(2),
                *_block(width=first, out=second),
                *_block(width=second, out=third),
                nn.MaxPool3d(2),
                nn.Dropout(config.dropout),
            )
            depth, height, steps = (
                config.input_channels // 4,
                frequencies // 4,
                frames // 4,
            )
            self.cnn_projection = nn.Linear(third * depth * height, config.embedding)
            self.cnn_encoder = (
                _Encoder(config=config, steps=steps)
                if architecture == "serial"
                else None
            )
        if architecture in ("transformer", "parallel"):
            self.frame_projection = nn.Linear(
                config.input_channels * frequencies, config.embedding
            )
            self.frame_encoder = _Encoder(config=config, steps=frames)
        if architecture == "parallel":
            self.gate = nn.Linear(2 * config.embedding, config.embedding)
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout), nn.Linear(config.embedding, config.num_classes)
        )

    def spectrogram(self, *, batch_x: Tensor) -> Tensor:
        """Per-channel z-scored log power, `[B, channels, frequencies, frames]`."""
        batch, length, channels = batch_x.shape
        signal = batch_x.transpose(1, 2).reshape(batch * channels, length)
        spectrum = torch.stft(
            signal,
            n_fft=self.config.window,
            hop_length=self.config.hop,
            window=self.hamming,
            center=False,
            return_complex=True,
        )
        power = torch.log(spectrum.abs() ** 2 + 1e-10)
        power = power.reshape(batch, channels, *power.shape[1:])
        mean = power.mean(dim=(2, 3), keepdim=True)
        spread = power.std(dim=(2, 3), keepdim=True)
        return (power - mean) / torch.where(spread > 0, spread, 1)

    def classification(self, *, batch_x: Tensor) -> Tensor:
        volume = self.spectrogram(batch_x=batch_x)
        architecture = self.config.architecture
        outputs = []
        if architecture != "transformer":
            features = self.cnn(volume[:, None])
            # [B, filters, channels, frequencies, frames] -> one vector per frame.
            sequence = features.permute(0, 4, 1, 2, 3).flatten(start_dim=2)
            embedded = self.cnn_projection(sequence)
            if self.cnn_encoder is not None:
                embedded = self.cnn_encoder(embedded)
            outputs.append(embedded[:, -1])
        if architecture in ("transformer", "parallel"):
            frames = volume.permute(0, 3, 1, 2).flatten(start_dim=2)
            outputs.append(self.frame_encoder(self.frame_projection(frames))[:, -1])
        summary = outputs[0]
        if architecture == "parallel":
            gate = torch.sigmoid(self.gate(torch.cat(outputs, dim=1)))
            summary = gate * outputs[0] + (1 - gate) * outputs[1]
        scores = self.classifier(summary)
        return torch.relu(scores) if self.config.output_relu else scores


class _Encoder(nn.Module):
    """Learnable positional encoding and a post-norm Transformer encoder."""

    def __init__(self, *, config: CNN3DTransformer.Config, steps: int) -> None:
        super().__init__()
        self.position = nn.Parameter(torch.zeros(1, steps, config.embedding))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                config.embedding,
                config.heads,
                config.feedforward,
                config.dropout,
                batch_first=True,
            ),
            config.transformer_layers,
            enable_nested_tensor=False,
        )

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        return self.encoder(values + self.position)


def _block(*, width: int, out: int) -> list[nn.Module]:
    return [nn.Conv3d(width, out, 3, padding=1), nn.BatchNorm3d(out), nn.ReLU()]
