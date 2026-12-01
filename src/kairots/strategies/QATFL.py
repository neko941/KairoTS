"""QAT-FL (Fang et al., IEEE TMLCN 2026, doi:10.1109/TMLCN.2025.3635050): quantization-aware local training with quantized updates.

Algorithm 1: each selected client runs `epochs - qat_epochs` plain epochs (tau), then `qat_epochs` epochs (M) with fake-quantized weights (Eq. 21).
Fake quantization quantizes all trainable parameters as one vector with the upload's quantizer (Section III-C); its gradient is the identity (STE, Eq. 12).
The client uploads its quantized update `Q(w_local - w_k)`; the server adds the unweighted mean of the decoded updates (Eq. 22).
The paper does not describe the download; it is the full-precision global model, as in FedAvg.

`quantizer: "uniform"` (default) is Section III-A: stochastic rounding (Eq. 7) with fresh draws per batch, billed `d * bits + d + 32` bits (Eq. 11).
`quantizer: "lloyd_max"` is Section III-C: nearest of `2**bits` k-means levels (Eq. 15), billed `d * bits` indices plus a 32-bit codebook entry per level.
Its G-STE slope (Eq. 14) is read in the code domain of the cited N2UQ, which is the identity once values are dequantized.
`adaptive_bits: true` sets each round's bits by Eqs. 28 and 31, `ceil(log2(sqrt(f(w_0) / f(w_k)) * 2**bits))`, clamped to 1..16.
`f(w_k)` is the selected clients' mean training loss of the previous round, sent as one uplink scalar; the bit count costs one downlink byte."""

import math
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor, nn
from torch.func import functional_call

from kairots.runtime.contracts import Job, Message, Result
from kairots.strategies.Quantized import Quantized

QUANTIZERS = ("uniform", "lloyd_max")
MAX_BITS = 16
# Downlink key carrying the round's bit count under adaptive bits.
BITS_KEY = "QATFL.bits"


class QATFL(Quantized):
    GROUP = "Federated"
    REQUIRES = {"learner.name": ("Gradient",)}

    @dataclass(kw_only=True)
    class Config(Quantized.Config):
        name: str = "QATFL"
        # n_b: bits per quantized value, 2**bits levels; the starting bits under adaptive_bits.
        bits: int = 4
        # M: the last epochs of each local update that train with fake quantization.
        qat_epochs: int = 1
        quantizer: str = "uniform"
        adaptive_bits: bool = False

        def __post_init__(self) -> None:
            if isinstance(self.bits, bool) or not 1 <= self.bits <= MAX_BITS:
                raise ValueError(f"QATFL bits must be between 1 and {MAX_BITS}")
            if isinstance(self.qat_epochs, bool) or self.qat_epochs < 0:
                raise ValueError("QATFL qat_epochs must be >= 0")
            if self.quantizer not in QUANTIZERS:
                raise ValueError(f"QATFL quantizer must be one of {QUANTIZERS}")

    def __init__(self, *, config: Config) -> None:
        self.config = config
        # Server state under adaptive bits: f(w_0) and the current round's bits.
        # ponytail: not checkpointed, so a resumed run restarts from `bits`.
        self.first_loss: float | None = None
        self.round_bits = config.bits

    @staticmethod
    def validate(*, experiment: Any) -> None:
        if experiment.strategy.qat_epochs > experiment.learner.epochs:
            raise ValueError("QATFL qat_epochs must not exceed learner.epochs")

    @dataclass(kw_only=True)
    class Client(Quantized.Client):
        bits: int = 4
        qat_epochs: int = 1
        quantizer: str = "uniform"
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
            loss = 0.0
            plain = epochs - self.qat_epochs
            fake = _FakeQuantized(
                model=model,
                bits=self.bits,
                quantizer=self.quantizer,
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

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        downlink = super().build_downlink(
            global_params=global_params, client_id=client_id
        )
        if not self.config.adaptive_bits:
            return downlink
        bits = torch.tensor(self.round_bits, dtype=torch.uint8)
        return replace(downlink, tensors={**downlink.tensors, BITS_KEY: bits})

    def client(self, *, job: Job) -> Any:
        return self.Client(
            bits=self.config.bits,
            qat_epochs=self.config.qat_epochs,
            quantizer=self.config.quantizer,
            # Separate fake-quantization noise from batch draws and upload rounding.
            seed=job.seed ^ 0x9E3779B9,
        )

    def client_update(self, *, worker: Any, job: Job) -> Result:
        # Algorithm 1 restarts local training from w_k each round; no optimizer state carries over.
        job = replace(job, state=replace(job.state, optimizer_state={}))
        if not self.config.adaptive_bits:
            return super().client_update(worker=worker, job=job)
        tensors = dict(job.downlink.tensors)
        bits = int(tensors.pop(BITS_KEY))
        job = replace(job, downlink=replace(job.downlink, tensors=tensors))
        this_round = QATFL(config=replace(self.config, bits=bits))
        result = Quantized.client_update(this_round, worker=worker, job=job)
        uplink = replace(
            result.uplink, scalars={"train_loss": result.metrics["train_loss"]}
        )
        return replace(result, uplink=uplink)

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if self.config.adaptive_bits and uplinks:
            loss = sum(message.scalars["train_loss"] for message in uplinks) / len(
                uplinks
            )
            if self.first_loss is None:
                self.first_loss = loss
            levels = math.sqrt(self.first_loss / loss) * 2**self.config.bits
            self.round_bits = min(MAX_BITS, max(1, math.ceil(math.log2(levels))))
        return super().aggregate(uplinks=uplinks, global_params=global_params)

    def quantize(self, *, vector: Tensor, generator: torch.Generator) -> Tensor:
        if self.config.quantizer == "lloyd_max":
            return lloyd_max(vector=vector, bits=self.config.bits)
        return quantize(vector=vector, bits=self.config.bits, generator=generator)

    def encoded_bytes(self, *, numel: int) -> int | None:
        bits = self.config.bits
        if self.config.quantizer == "lloyd_max":
            return math.ceil((numel * bits + 32 * 2**bits) / 8)
        return math.ceil((numel * bits + numel + 32) / 8)


def quantize(*, vector: Tensor, bits: int, generator: torch.Generator) -> Tensor:
    """Eqs. 7-10: affine scale and zero point, stochastic rounding, dequantization.

    Levels are clamped to the `2**bits` codes, as in the cited quantizer of Nagel et al. (arXiv:2106.08295)."""
    top = 2**bits - 1
    low, high = vector.min(), vector.max()
    if low == high:
        return vector
    scale = (high - low) / top
    zero = top - torch.round(high / scale)
    scaled = vector / scale + zero
    lower = scaled.floor()
    noise = torch.rand(vector.shape, generator=generator, device=generator.device)
    noise = noise.to(vector.device)
    level = (lower + (noise < scaled - lower)).clamp(0, top)
    return (level - zero) * scale


def lloyd_max(*, vector: Tensor, bits: int, iterations: int = 20) -> Tensor:
    """Eqs. 15-17 by 1-D k-means: thresholds are midpoints of adjacent levels, levels are their cells' means.

    Levels start evenly spaced over the range; an empty cell keeps its level."""
    low, high = vector.min(), vector.max()
    if low == high:
        return vector
    levels = torch.linspace(low.item(), high.item(), 2**bits, device=vector.device)
    for _ in range(iterations):
        cell = torch.bucketize(vector, (levels[1:] + levels[:-1]) / 2)
        sums = torch.zeros_like(levels).index_add_(0, cell, vector)
        counts = torch.zeros_like(levels).index_add_(0, cell, torch.ones_like(vector))
        levels = torch.where(counts > 0, sums / counts.clamp(min=1), levels)
    return levels[torch.bucketize(vector, (levels[1:] + levels[:-1]) / 2)]


class _FakeQuantized(nn.Module):
    """Runs `model` on fake-quantized trainable parameters; gradients reach the real ones (STE)."""

    def __init__(
        self,
        *,
        model: nn.Module,
        bits: int,
        quantizer: str,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        self.model = model
        self.bits = bits
        self.quantizer = quantizer
        self.generator = generator

    def forward(self, *, batch_x: Tensor) -> Any:
        named = [
            (name, parameter)
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        ]
        flat = torch.cat([parameter.detach().reshape(-1) for _, parameter in named])
        if self.quantizer == "lloyd_max":
            fake = lloyd_max(vector=flat, bits=self.bits)
        else:
            fake = quantize(vector=flat, bits=self.bits, generator=self.generator)
        parameters = {}
        offset = 0
        for name, parameter in named:
            values = fake[offset : offset + parameter.numel()].view_as(parameter)
            parameters[name] = parameter + (values - parameter).detach()
            offset += parameter.numel()
        return functional_call(self.model, parameters, kwargs={"batch_x": batch_x})
