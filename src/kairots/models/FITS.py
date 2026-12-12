"""Forecast by interpolating the complex spectrum of the input window.

Title: FITS: Modeling Time Series with $10k$ Parameters
Authors: Xu et al.
Venue: International Conference on Learning Representations, 2024
DOI: none
Preprint: arXiv:2307.03756v3
Code: https://github.com/VEWOXIC/FITS/tree/d040bb015b6299da26d879b90dd19c80fb72c160
ID: 339
Family: Model > Linear
Tasks: Forecasting, Anomaly detection
OpenReview: https://openreview.net/forum?id=bWcnvZ3qMb

Each window is normalized per instance (RIN), moved to the frequency domain with rFFT and cut by a low-pass filter.
One complex linear layer maps the kept `cutoff_frequency` bins to `cutoff_frequency * (L + H) / L` bins.
The result is zero-padded, inverted with irFFT to the input window plus horizon, scaled by `(L + H) / L` and de-normalized.

The cutoff is the `harmonic`-th harmonic of the dominant period `base_period`, as in the official code: `(L // base_period + 1) * harmonic + 10`.
The paper's parameter counts (Table 5) follow this formula, so it is the paper's cutoff too.
`backcast` supervises the reconstructed input window together with the horizon (the paper's "B+F"); off trains on the horizon only ("F").

Under the AnomalyDetection task (`reconstruct`, Sec. 5 and the code's `AD/`), the window of L steps is downsampled by `downsample` (every `downsample`-th step).
FITS interpolates those L / `downsample` steps back to L steps, and the reconstruction error scores anomalies.

Paper vs code:

- The code's `train_mode 2` (train B+F, then fine-tune on F from the best checkpoint) is not in the paper.
  Its reported cells use it, so the configs run it as a `then` stage with `model.backcast` false.
- `form` "complex" is the code's `FITS`: a complex `nn.Linear`, whose imaginary weight and bias start at zero (cast from a real initialization).
  `form` "real" is the code's `Real_FITS`: two real `nn.Linear` layers, both initialized, whose biases enter as real - imag and real + imag.
  Both store the real and imaginary parts as separate parameters.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from kairots.models.base import Model


class FITS(Model):
    GROUP = "Linear"
    TASKS = ("Forecasting", "AnomalyDetection")

    @dataclass(kw_only=True)
    class Config:
        name: str = "FITS"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 24
        input_channels: int = 7
        # Dominant period in steps (24 hourly, 96 for 15-minute, 144 for 10-minute data).
        base_period: int = 24
        # Low-pass cutoff at this harmonic of the dominant period.
        harmonic: int = 2
        # Kept frequency bins; 0 derives them from `base_period` and `harmonic`.
        cutoff_frequency: int = 0
        # One complex layer per channel instead of one shared by all.
        individual: bool = False
        # Supervise the reconstructed input window as well as the horizon.
        backcast: bool = False
        # "complex" (the code's FITS) or "real" (the code's Real_FITS).
        form: str = "complex"
        # Set by the AnomalyDetection task: reconstruct the window from a downsampled copy.
        reconstruct: bool = False
        # Downsampling rate of the window under `reconstruct` (the code's `DSR`).
        downsample: int = 4

        def __post_init__(self) -> None:
            if min(self.input_length, self.output_length, self.input_channels) <= 0:
                raise ValueError("FITS dimensions must be positive")
            if self.form not in ("complex", "real"):
                raise ValueError("FITS form is complex or real")
            if self.reconstruct and (
                self.downsample < 1 or self.input_length % self.downsample
            ):
                raise ValueError(
                    "FITS downsample must be positive and divide the window length"
                )
            if self.reconstruct and self.backcast:
                raise ValueError("FITS backcast applies to forecasting only")
            context = self.lengths()[0]
            if self.cutoff_frequency == 0:
                if min(self.base_period, self.harmonic) <= 0:
                    raise ValueError("FITS base_period and harmonic must be positive")
                self.cutoff_frequency = (
                    context // self.base_period + 1
                ) * self.harmonic + 10
            # rFFT of the model's input has context // 2 + 1 bins.
            self.cutoff_frequency = min(self.cutoff_frequency, context // 2 + 1)

        def lengths(self) -> tuple[int, int]:
            """The model's input length and the length of the series it returns."""
            if self.reconstruct:
                return self.input_length // self.downsample, self.input_length
            return self.input_length, self.input_length + self.output_length

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        context, total = config.lengths()
        self.ratio = total / context
        kept = config.cutoff_frequency
        width = int(kept * self.ratio)
        layers = config.input_channels if config.individual else 1
        bound = 1 / math.sqrt(kept)
        self.weight_real = nn.Parameter(torch.empty(layers, width, kept))
        self.weight_imag = nn.Parameter(torch.empty(layers, width, kept))
        self.bias_real = nn.Parameter(torch.empty(layers, width))
        self.bias_imag = nn.Parameter(torch.empty(layers, width))
        for parameter in self.parameters():
            nn.init.uniform_(parameter, -bound, bound)
        if config.form == "complex":
            # A real-initialized complex Linear cast to cfloat has zero imaginary parts.
            nn.init.zeros_(self.weight_imag)
            nn.init.zeros_(self.bias_imag)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        values = batch_x[..., : config.input_channels]
        if config.reconstruct:
            values = values[:, :: config.downsample]
        mean = values.mean(dim=1, keepdim=True)
        centered = values - mean
        # Unbiased variance, as torch.var in the official code.
        deviation = torch.sqrt(centered.var(dim=1, keepdim=True) + 1e-5)
        spectrum = torch.fft.rfft(centered / deviation, dim=1)[
            :, : config.cutoff_frequency
        ]
        # [batch, bins, channels] -> [batch, channels, bins] for the per-channel layer.
        real, imag = spectrum.real.transpose(1, 2), spectrum.imag.transpose(1, 2)
        bias_real, bias_imag = self.bias_real, self.bias_imag
        if config.form == "real":
            # Real_FITS adds each layer's bias: Lr(xr) - Li(xi) and Lr(xi) + Li(xr).
            bias_real, bias_imag = bias_real - bias_imag, bias_real + bias_imag
        out_real = (
            torch.einsum("bci,cwi->bcw", real, self.weight_real)
            - torch.einsum("bci,cwi->bcw", imag, self.weight_imag)
            + bias_real
        )
        out_imag = (
            torch.einsum("bci,cwi->bcw", real, self.weight_imag)
            + torch.einsum("bci,cwi->bcw", imag, self.weight_real)
            + bias_imag
        )
        total = config.lengths()[1]
        padded = torch.zeros(
            values.shape[0],
            total // 2 + 1,
            values.shape[2],
            dtype=spectrum.dtype,
            device=values.device,
        )
        padded[:, : out_real.shape[2]] = torch.complex(out_real, out_imag).transpose(
            1, 2
        )
        series = torch.fft.irfft(padded, n=total, dim=1) * self.ratio * deviation + mean
        if config.reconstruct or (self.training and config.backcast):
            return series
        return series[:, -config.output_length :]

    def supervision(self, *, batch_x: Tensor, batch_y: Tensor) -> Tensor:
        """Training target: the input window and horizon under `backcast`, else the horizon."""
        if not (self.training and self.config.backcast):
            return batch_y
        return torch.cat([batch_x[..., : self.config.input_channels], batch_y], dim=1)
