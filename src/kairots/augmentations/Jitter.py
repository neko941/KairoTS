"""Add Gaussian noise to training inputs while preserving targets.

Title: Data Augmentation of Wearable Sensor Data for Parkinson's Disease Monitoring using Convolutional Neural Networks
Authors: Um et al.
Venue: ACM International Conference on Multimodal Interaction, 2017
DOI: none
Preprint: arXiv:1706.00527v1
Code: none
ID: 3040592
Family: Augmentation
Tasks: Classification

TSLib `utils/augmentation.py`: add Gaussian noise with standard deviation `sigma` to training inputs; targets are untouched.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class Jitter:
    GROUP = "Values"

    @dataclass(kw_only=True)
    class Config:
        name: str = "Jitter"
        sigma: float = 0.03

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def apply(self, *, batch_x: Tensor, generator: torch.Generator) -> Tensor:
        noise = torch.randn(batch_x.shape, generator=generator, dtype=batch_x.dtype)
        return batch_x + self.config.sigma * noise.to(batch_x.device)
