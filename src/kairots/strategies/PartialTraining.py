"""Partial-training branch of `Heterogeneous`: the server owns one model and splits it into parts that clients train.

Each client trains and uploads only its part; a part may be any set of elements of the global tensors.
The server averages each element, unweighted, over the round's clients holding it, and keeps the global value elsewhere.
`Heterogeneous` sends no sample count, so there is nothing to weight by.
`grid` says which global positions a client's tensor holds; the default is the whole tensor.

Two transports branch from it.
`Sliced` sends each client a physically smaller model cut from the global one.
`Masked` sends a full-shape model and masks training."""

import bisect
import itertools
import random
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn

from kairots.registry import get, info
from kairots.runtime.contracts import Job, Message, Result
from kairots.runtime.device import execution_device
from kairots.strategies.base import Strategy
from kairots.strategies.Heterogeneous import Heterogeneous

STATISTICS = "statistics"
_STATISTICS = (".running_mean", ".running_var")


class PartialTraining(Heterogeneous):
    ABSTRACT = True
    rates: dict[int, float]
    fixed: dict[int, int]
    draw_seed: str

    @dataclass(kw_only=True)
    class WidthConfig(Heterogeneous.Config):
        model_rates: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125, 0.0625)
        proportions: tuple[float, ...] = ()
        assignment: Literal["dynamic", "fix"] = "dynamic"
        scale: bool = True
        static_norm: bool = True
        mask: bool = True

        def __post_init__(self) -> None:
            if not self.model_rates or any(not 0 < r <= 1 for r in self.model_rates):
                raise ValueError("model_rates must lie in (0, 1]")
            if self.proportions and (
                len(self.proportions) != len(self.model_rates)
                or any(p <= 0 for p in self.proportions)
            ):
                raise ValueError("proportions are positive, one per model rate")
            if self.assignment not in ("dynamic", "fix"):
                raise ValueError("assignment is dynamic or fix")

    @dataclass(kw_only=True)
    class Client(Strategy.Client):
        rate: float = 1.0
        scaled: tuple[str, ...] = ()
        labels: tuple[int, ...] = ()

        def fit(self, *, model: Any, **arguments: Any) -> float:
            """Fit with the Scaler on the `scaled` modules' outputs and, with `labels`, the other labels' logits zeroed."""
            handles = [
                model.get_submodule(name).register_forward_hook(self.scaler)
                for name in self.scaled
            ]
            if self.labels:
                handles.append(model.register_forward_hook(self.masker))
            try:
                return super().fit(model=model, **arguments)
            finally:
                for handle in handles:
                    handle.remove()

        def scaler(  # positional: forward-hook signature.
            self, module: nn.Module, arguments: Any, output: Tensor
        ) -> Tensor:
            return output / self.rate if module.training else output

        def masker(  # positional: forward-hook signature.
            self, module: nn.Module, arguments: Any, output: Tensor
        ) -> Tensor:
            if not module.training:
                return output
            held = torch.zeros(output.shape[-1], dtype=torch.bool, device=output.device)
            held[list(self.labels)] = True
            return output.masked_fill(~held, 0)

    def select_width_clients(
        self,
        *,
        config: WidthConfig,
        client_ids: list[int],
        current_iteration: int,
        seed: int,
    ) -> list[int]:
        selected, levels = self.select_levels(
            count=len(config.model_rates),
            proportions=config.proportions,
            assignment=config.assignment,
            client_ids=client_ids,
            current_iteration=current_iteration,
            seed=seed,
        )
        self.rates = {c: config.model_rates[levels[c]] for c in selected}
        return selected

    def select_levels(
        self,
        *,
        count: int,
        proportions: tuple[float, ...],
        assignment: str,
        client_ids: list[int],
        current_iteration: int,
        seed: int,
    ) -> tuple[list[int], dict[int, int]]:
        """The round's clients and each one's level index in 0..count-1.

        "dynamic" draws every selected client's level by `proportions` each round.
        "fix" gives consecutive blocks of clients fixed levels in the same proportions."""
        selected = super().select_clients(
            client_ids=client_ids, current_iteration=current_iteration, seed=seed
        )
        self.draw_seed = f"{seed}:{current_iteration}"
        weights = proportions or (1.0,) * count
        if assignment == "dynamic":
            draw = random.Random(f"{seed}:model_rate")
            return selected, {
                c: draw.choices(range(count), weights)[0] for c in selected
            }
        if not self.fixed:
            # Consecutive blocks of clients, sized by the proportions.
            bounds = list(itertools.accumulate(w / sum(weights) for w in weights))
            ordered = sorted(client_ids)
            self.fixed = {
                c: min(
                    bisect.bisect_right(bounds, (position + 0.5) / len(ordered)),
                    count - 1,
                )
                for position, c in enumerate(ordered)
            }
        return selected, {c: int(self.fixed[c]) for c in selected}

    def refresh(
        self, *, global_params: dict[str, Tensor], query: Any, by_batch: bool = False
    ) -> dict[str, Tensor]:
        """Static batch normalization: the sample-weighted mean of every training client's statistics of the global model."""
        names = [name for name in global_params if name.endswith(_STATISTICS)]
        if not getattr(self.config, "static_norm", False) or not names:
            return global_params
        answers: list[Result] = query(operation=STATISTICS, tensors=global_params)
        count = "train_batches" if by_batch else "train_samples"
        total = sum(answer.uplink.scalars[count] for answer in answers)
        refreshed = dict(global_params)
        for name in names:
            refreshed[name] = sum(
                (
                    answer.uplink.scalars[count] / total * answer.uplink.tensors[name]
                    for answer in answers
                ),
                torch.zeros_like(global_params[name]),
            ).to(global_params[name])
        if by_batch:
            for name in global_params:
                if name.endswith(".num_batches_tracked"):
                    refreshed[name] = torch.full_like(global_params[name], total)
        return refreshed

    @staticmethod
    def statistics(*, worker: Any, job: Job, by_batch: bool = False) -> Result:
        """The batch-norm statistics of the downlinked model over this client's train windows, cumulative over batches."""
        experiment = worker.client_experiment(client_id=job.client_id)
        runtime = worker.experiment.runtime
        device = execution_device(
            policy=runtime.device,
            remote=info(category="runtime/executors", name=runtime.name).get(
                "REMOTE", False
            ),
            num_gpus=runtime.num_gpus,
        )
        # The pass runs in train mode (dropout active): seed it from the job, as a fit
        # job is, so the statistics do not depend on which jobs the worker ran before.
        torch.manual_seed(job.seed)
        model = get(category="models", name=experiment.model.name)(
            config=experiment.model
        )
        model.load_state_dict(job.downlink.tensors)
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.reset_running_stats()
                module.momentum = None
        model.to(device).train()
        task, view, _ = worker.components(client_id=job.client_id)
        data = worker.client_data(client_id=job.client_id)
        input_length, output_length, offset_length = experiment.lengths()
        generator = torch.Generator().manual_seed(job.seed)
        samples = 0
        batches = 0
        with torch.no_grad():
            for batch_x, batch_y in view.batches(
                values=data.values,
                windows=data.splits["train"],
                input_length=input_length,
                output_length=output_length,
                offset_length=offset_length,
                batch_size=experiment.data.source.batch_size,
                shuffle=False,
                generator=generator,
            ):
                batch_x, _ = task.prepare(
                    batch_x=batch_x,
                    batch_y=batch_y,
                    output_length=output_length,
                    generator=generator,
                )
                model(batch_x=batch_x.to(device))
                samples += len(batch_x)
                batches += 1
        return Result(
            operation_id=job.operation_id,
            uplink=Message(
                sender=job.downlink.receiver,
                receiver=job.downlink.sender,
                tensors={
                    name: value.cpu()
                    for name, value in model.state_dict().items()
                    if name.endswith(_STATISTICS)
                },
                scalars=(
                    {"train_batches": float(batches)}
                    if by_batch
                    else {"train_samples": float(samples)}
                ),
            ),
            state=job.state,
            metrics={},
            train_samples=samples,
        )

    @staticmethod
    def labels(*, worker: Any, job: Job) -> tuple[int, ...]:
        """The labels in this client's train windows; none for tasks without integer labels."""
        experiment = worker.client_experiment(client_id=job.client_id)
        if not hasattr(experiment.model, "num_classes"):
            return ()
        _, view, _ = worker.components(client_id=job.client_id)
        data = worker.client_data(client_id=job.client_id)
        input_length, output_length, offset_length = experiment.lengths()
        seen: set[int] = set()
        for _, batch_y in view.batches(
            values=data.values,
            windows=data.splits["train"],
            input_length=input_length,
            output_length=output_length,
            offset_length=offset_length,
            batch_size=experiment.data.source.batch_size,
            shuffle=False,
            generator=torch.Generator().manual_seed(job.seed),
        ):
            if batch_y.is_floating_point():
                return ()
            seen.update(batch_y.flatten().tolist())
        return tuple(sorted(seen))

    @staticmethod
    def mask_classifier(
        *, tensors: dict[str, Tensor], config: Any, labels: tuple[int, ...]
    ) -> None:
        """Mark classifier rows for absent labels as untrained in the uplink."""
        if not labels:
            return
        missing = torch.ones(config.num_classes, dtype=torch.bool)
        missing[list(labels)] = False
        for name in _classifier(config=config):
            value = tensors[name]
            tensors[name] = value.masked_fill(
                missing.view(-1, *[1] * (value.ndim - 1)), float("nan")
            )

    def grid(
        self, *, name: str, full: torch.Size, sub: torch.Size, client_id: int
    ) -> list[Tensor]:
        """Per axis, the global positions a client's tensor holds: the whole tensor here."""
        return [torch.arange(size) for size in full]

    def uplink_weight(self, *, message: Message) -> float:
        """A client's weight in the per-element mean: 1, unweighted; FjORD weights by data amount."""
        return 1.0

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Each element: the mean over the clients holding it (not NaN), weighted by `uplink_weight`, else its global value."""
        merged = {}
        for name, value in global_params.items():
            held = [
                (
                    int(message.sender.split(":")[1]),
                    message.tensors[name],
                    self.uplink_weight(message=message),
                )
                for message in uplinks
                if name in message.tensors
            ]
            if not value.is_floating_point() or not held:
                merged[name] = value
                continue
            if value.ndim == 0:
                weights = torch.tensor([weight for *_, weight in held])
                merged[name] = (
                    torch.stack([tensor for _, tensor, _ in held]).to(weights) * weights
                ).sum().to(value) / weights.sum().to(value)
                continue
            total = torch.zeros_like(value)
            count = torch.zeros_like(value)
            for client_id, tensor, weight in held:
                where = torch.meshgrid(
                    *self.grid(
                        name=name,
                        full=value.shape,
                        sub=tensor.shape,
                        client_id=client_id,
                    ),
                    indexing="ij",
                )
                # A NaN element is not held (Sliced `mask`: a missing label's row).
                tensor = tensor.to(value.dtype)
                total.index_put_(
                    where, weight * tensor.nan_to_num(0.0), accumulate=True
                )
                count.index_put_(
                    where, weight * (~tensor.isnan()).to(value.dtype), accumulate=True
                )
            merged[name] = torch.where(
                count > 0, total / torch.where(count > 0, count, 1), value
            )
        return merged


def _classifier(*, config: Any) -> tuple[str, ...]:
    """The weight and bias of the last linear layer writing the class logits."""
    model = _meta(config=config)
    last = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and module.out_features == config.num_classes
    ][-1]
    return tuple(
        f"{last}.{kind}" for kind, _ in model.get_submodule(last).named_parameters()
    )


def _meta(*, config: Any) -> nn.Module:
    """The model's structure without memory, for shapes and layouts."""
    with torch.device("meta"):
        return get(category="models", name=config.name)(config=config)
