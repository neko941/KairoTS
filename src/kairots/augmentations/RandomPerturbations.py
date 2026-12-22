"""Four per-sample perturbations of training inputs, each applied with its own probability; targets are untouched.

Title: Attention-Enhanced Dual-Branch ConvNeXt-BiLSTM Network for Subject-Independent EEG Seizure Detection
Authors: Chowdhury and Hossain
Venue: preprint
DOI: none
Preprint: arXiv:2609.22141v1
Code: none
ID: 3468708
Family: Augmentation
Tasks: Classification

In order: Gaussian noise of standard deviation `noise_sigma`, then a circular time shift of up to `shift_fraction` of the window.
Next, amplitude scaling by a factor drawn uniformly from `scale_range`.
Last, a frequency-domain perturbation multiplies each real-FFT bin by `1 + N(0, frequency_sigma)`.
The probabilities are `noise_probability`, `shift_probability`, `scale_probability` and `frequency_probability`.
The defaults are arXiv:2609.22141's probabilities (0.30, 0.25, 0.20, 0.15); it does not state the magnitudes.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.augmentations._common import randn


@dataclass(kw_only=True)
class RandomPerturbations:
    GROUP = "Combined"

    @dataclass(kw_only=True)
    class Config:
        name: str = "RandomPerturbations"
        noise_probability: float = 0.30
        noise_sigma: float = 0.05
        shift_probability: float = 0.25
        shift_fraction: float = 0.1
        scale_probability: float = 0.20
        scale_range: tuple[float, float] = (0.8, 1.2)
        frequency_probability: float = 0.15
        frequency_sigma: float = 0.1

        def __post_init__(self) -> None:
            probabilities = (
                self.noise_probability,
                self.shift_probability,
                self.scale_probability,
                self.frequency_probability,
            )
            if not all(0 <= probability <= 1 for probability in probabilities):
                raise ValueError("RandomPerturbations probabilities must be in [0, 1]")

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def apply(self, *, batch_x: Tensor, generator: torch.Generator) -> Tensor:
        config = self.config
        samples, length, _ = batch_x.shape

        def chosen(*, probability: float) -> Tensor:
            draw = torch.rand(samples, generator=generator) < probability
            return draw.to(batch_x.device)[:, None, None]

        noise = config.noise_sigma * randn(
            shape=tuple(batch_x.shape), batch_x=batch_x, generator=generator
        )
        batch_x = torch.where(
            chosen(probability=config.noise_probability), batch_x + noise, batch_x
        )
        largest = int(config.shift_fraction * length)
        shifts = torch.randint(-largest, largest + 1, (samples,), generator=generator)
        positions = (torch.arange(length)[None] - shifts[:, None]) % length
        shifted = batch_x.gather(
            1, positions.to(batch_x.device)[..., None].expand_as(batch_x)
        )
        batch_x = torch.where(
            chosen(probability=config.shift_probability), shifted, batch_x
        )
        low, high = config.scale_range
        factors = low + (high - low) * torch.rand(samples, generator=generator)
        scaled = batch_x * factors.to(batch_x)[:, None, None]
        batch_x = torch.where(
            chosen(probability=config.scale_probability), scaled, batch_x
        )
        spectrum = torch.fft.rfft(batch_x.float(), dim=1)
        gains = 1 + config.frequency_sigma * randn(
            shape=(samples, spectrum.shape[1], batch_x.shape[2]),
            batch_x=batch_x.float(),
            generator=generator,
        )
        perturbed = torch.fft.irfft(spectrum * gains, n=length, dim=1).to(batch_x.dtype)
        return torch.where(
            chosen(probability=config.frequency_probability), perturbed, batch_x
        )
