"""Quantization family: values pass through a lossy codec, on the wire (`RealQuantized`) or in the training forward pass (`FakeQuantized`).

Leaves define the codec (`quantize`)."""

from typing import Any

import torch
from torch import Tensor

from kairots.runtime.contracts import Job
from kairots.strategies.Traditional import Traditional


class Quantized(Traditional):
    ABSTRACT = True

    def quantize(self, *, vector: Tensor, generator: torch.Generator) -> Tensor:
        """Return the dequantized values of `vector`."""
        raise NotImplementedError

    def client(self, *, job: Job) -> Any:
        """The client that trains this job; default: plain local training."""
        return self.Client()
