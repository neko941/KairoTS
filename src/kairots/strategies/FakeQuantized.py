"""Fake-quantization branch of `Quantized`: local training runs its last epochs on quantize-dequantize weights.

The forward pass uses the dequantized parameters, and the straight-through estimator passes gradients to the full-precision ones.
Nothing changes on the wire; combine with `RealQuantized` to also quantize the upload.
Leaves build `Client` with the number of fake-quantized epochs and a picklable codec `quantize(vector, generator)`."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.func import functional_call

from kairots.strategies.Quantized import Quantized


class FakeQuantized(Quantized):
    ABSTRACT = True

    @dataclass(kw_only=True)
    class Client(Quantized.Client):
        # The last epochs of each local update that train on fake-quantized weights.
        fake_epochs: int = 1
        codec: Callable[..., Tensor] | None = None
        seed: int = 0

        def fit(
            self,
            *,
            learner: Any,
            model: Any,
            optimizer: Any,
            batches: Any,
            epochs: int,
            device: Any,
            loss_function: Any,
            reference_parameters: dict[str, Tensor],
        ) -> float:
            if self.codec is None:
                raise ValueError("FakeQuantized client needs a codec")
            loss = 0.0
            plain = epochs - self.fake_epochs
            fake = FakeQuantizedForward(
                model=model,
                codec=self.codec,
                generator=torch.Generator(device=device).manual_seed(self.seed),
            )
            for epoch in range(epochs):
                loss = learner.fit_epoch(
                    model=model if epoch < plain else fake,
                    optimizer=optimizer,
                    batches=batches,
                    device=device,
                    loss_function=loss_function,
                    regularizer=lambda: torch.zeros((), device=device),
                )
            return loss


class FakeQuantizedForward(nn.Module):
    """Runs `model` on fake-quantized trainable parameters; gradients reach the real ones (STE)."""

    def __init__(
        self,
        *,
        model: nn.Module,
        codec: Callable[..., Tensor],
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        self.model = model
        self.codec = codec
        self.generator = generator

    def forward(self, *, batch_x: Tensor) -> Any:
        named = [
            (name, parameter)
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        ]
        flat = torch.cat([parameter.detach().reshape(-1) for _, parameter in named])
        fake = self.codec(vector=flat, generator=self.generator)
        parameters = {}
        offset = 0
        for name, parameter in named:
            values = fake[offset : offset + parameter.numel()].view_as(parameter)
            parameters[name] = parameter + (values - parameter).detach()
            offset += parameter.numel()
        return functional_call(self.model, parameters, kwargs={"batch_x": batch_x})
