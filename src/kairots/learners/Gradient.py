"""Gradient fitting with the N1 optimizer and numerical switches."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from kairots.learners.base import Learner, Learning
from kairots.registry import get
from kairots.runtime.contracts import TrainingBatch, TrainingExample
from kairots.runtime.device import move_tensor


@dataclass(kw_only=True)
class Gradient:
    GROUP = "Gradient"
    # Runs under runtime.device="multi_cuda", with a data-parallel model there.
    MULTI_CUDA = True
    PARALLEL = True

    @dataclass(kw_only=True)
    class Config(Learning.Config, Learner.Config):
        name: str = "Gradient"
        precision: str = "fp32"
        # PyTorch's default; true runs the fused kernel, faster on CUDA but rounding differently.
        fused_optimizer: bool = False
        # Gradient 2-norm above which every update is rescaled; 0 never clips.
        max_gradient_norm: float = 0.0

    def __init__(self, *, config: Config, parallel: bool = False) -> None:
        self.config = config
        self.parallel = parallel

    def optimizer(self, *, model: nn.Module) -> torch.optim.Optimizer:
        optimizer_type = get(category="optimizers", name=self.config.optimizer.name)
        # A model may set its own per-block rates (e.g. layer-wise decay).
        groups = getattr(model, "parameter_groups", None)
        return optimizer_type(config=self.config.optimizer).build(
            parameters=model.parameters()
            if groups is None
            else groups(learning_rate=self.config.learning_rate),
            learning_rate=self.config.learning_rate,
            fused=self.config.fused_optimizer,
        )

    def fit_epoch(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        batches: Iterable[TrainingExample],
        device: torch.device,
        loss_function: Any,
        regularizer: Any,
    ) -> float:
        model.train()
        autocast = self.config.precision == "bf16" and device.type in ("cuda", "mps")
        prediction_model = model
        if self.parallel:
            forward = (
                _BFloat16Forward(model=model, device_type=device.type)
                if autocast
                else model
            )
            prediction_model = nn.DataParallel(forward)
        loss_sum = torch.zeros((), device=device)
        count = 0
        for batch in batches:
            batch_x, batch_y = batch
            if not self.parallel:
                batch_x = move_tensor(tensor=batch_x, device=device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast,
            ):
                prediction = prediction_model(batch_x=batch_x)
                batch_y = move_tensor(tensor=batch_y, device=device, non_blocking=True)
                # A model may supervise more than the horizon (FITS also backcasts).
                supervision = getattr(model, "supervision", None)
                if self.parallel and supervision is not None:
                    batch_x = move_tensor(
                        tensor=batch_x, device=device, non_blocking=True
                    )
                target = (
                    batch_y
                    if supervision is None
                    else supervision(batch_x=batch_x, batch_y=batch_y)
                )
                loss = loss_function(prediction=prediction, target=target)
                if isinstance(batch, TrainingBatch):
                    target_b = move_tensor(
                        tensor=batch.target_b, device=device, non_blocking=True
                    )
                    mixing = move_tensor(tensor=batch.mixing, device=device)
                    if supervision is not None:
                        target_b = supervision(batch_x=batch_x, batch_y=target_b)
                    loss = mixing * loss + (1 - mixing) * loss_function(
                        prediction=prediction, target=target_b
                    )
                loss += regularizer()
            loss.backward()
            if self.config.max_gradient_norm:
                nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=self.config.max_gradient_norm
                )
            optimizer.step()
            loss_sum += loss.detach() * batch_y.numel()
            count += batch_y.numel()
        return float((loss_sum / max(count, 1)).item())


class _BFloat16Forward(nn.Module):
    def __init__(self, *, model: nn.Module, device_type: str = "cuda") -> None:
        super().__init__()
        self.model = model
        self.device_type = device_type

    def forward(self, *, batch_x: torch.Tensor) -> torch.Tensor:
        # Autocast's dtype is thread-local; set it inside each replica's forward.
        with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):
            return self.model(batch_x=batch_x)
