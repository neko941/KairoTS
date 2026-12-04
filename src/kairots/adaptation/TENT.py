"""Adapt normalization parameters by minimizing prediction entropy on unlabeled batches.

Title: TENT: FULLY TEST-TIME ADAPTATION BY ENTROPY MINIMIZATION
Authors: Wang et al.
Venue: International Conference on Learning Representations, 2021
DOI: none
Preprint: arXiv:2006.10726v3
Code: https://github.com/DequanWang/tent/tree/e9e926a668d85244c66a6d5c006efbd2b82e83e8
ID: 889107
Family: Adaptation
Tasks: Classification

It adapts only the affine parameters of the model's normalization layers.
It minimizes the mean Shannon entropy of class predictions on each unlabeled test batch.
"""

from dataclasses import dataclass

from torch import Tensor, nn


@dataclass(kw_only=True)
class TENT:
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "TENT"

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def parameters(self, *, model: nn.Module) -> list[nn.Parameter]:
        """Normalization scales and shifts, the only parameters TENT updates."""
        # LayerNorm/GroupNorm only; BatchNorm also needs TENT's test-batch
        # statistics (train mode, no running stats) once a model uses it.
        found = [
            parameter
            for module in model.modules()
            if isinstance(module, nn.LayerNorm | nn.GroupNorm)
            for parameter in module.parameters(recurse=False)
        ]
        if not found:
            raise ValueError("TENT needs a model with LayerNorm or GroupNorm layers")
        return found

    def objective(self, *, prediction: Tensor) -> Tensor:
        """Mean entropy of the softmax over class scores `[batch, num_classes]`."""
        return (
            -(prediction.softmax(dim=1) * prediction.log_softmax(dim=1)).sum(1).mean()
        )
