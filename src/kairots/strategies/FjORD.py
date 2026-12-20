"""Train nested Ordered Dropout submodels, sampling a width every local step.

Title: FjORD: Fair and Accurate Federated Learning under heterogeneous targets with Ordered Dropout
Authors: Horváth et al.
Venue: Conference on Neural Information Processing Systems, 2021
DOI: none
Preprint: arXiv:2102.13451v5
Code: none
ID: none
Family: Heterogeneous > PartialTraining > Sliced
Tasks: Classification, Language modeling
OpenReview: https://openreview.net/forum?id=4fLr7H5D_eT

Ordered Dropout keeps the first ceil(p * K) units of every hidden width (Sec. 3.1), as HeteroFL does, so submodels are nested.
Input and output layers keep their size.
Recurrent models slice every gate block at the same hidden positions.
That is `ODLSTM` in stevelaskaridis/ordered_dropout@b3283dbbb2eba8f0de1fc49747e757e614a7a5de.
The candidate widths are `model_rates`, uniform {0.2, ..., 1} (k = 5, Sec. 5).
Each client belongs to a tier with a maximum width p_max (`assignment` "fix", equal tiers by default).
It receives and returns only its p_max submodel.
At every local step it draws p uniformly from the widths up to p_max and updates only the p-submodel (Algorithm 1).
Each width keeps its own batch-norm statistics (Sec. 3.1).
The server holds one set per width, averaged over the clients that trained it, and scores the global model with the p = 1 set.
The server averages every element over the clients whose p_max holds it, weighted by their train samples (Eq. 1, WA).

`distill` is the optional self-distillation (Sec. 3.3), for classification.
With p below p_max the loss is (1 - alpha) CE(p) + alpha T^2 KL(teacher || student) + CE(p_max), and the teacher, the p_max submodel, is backpropagated.
alpha = T = 1 (the paper's best) leaves KL + CE(p_max); a step that draws p_max itself takes CE(p_max) alone.
The paper leaves open what "max" in its CE term means, the KL direction and the loss at p = p_max: these are this port's choices.

A client's optimizer starts fresh every round, as in Algorithm 1.
`keep_optimizer_state` (an option, off by default) keeps it between a client's rounds while its p_max is unchanged; a new p_max starts it fresh.
The eFD and FjORD + eFD baselines (Sec. 5) are the `eFD` strategy.
"""

import random
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

import torch
from torch import Tensor, nn
from torch.func import functional_call
from torch.nn import functional

from kairots.limits import Range, check
from kairots.runtime.contracts import Job, Message, Result
from kairots.strategies.PartialTraining import STATISTICS
from kairots.strategies.Sliced import Sliced, _First, nested_grid

_STATISTICS = (".running_mean", ".running_var", ".num_batches_tracked")


class FjORD(Sliced):
    GROUP = "Federated"
    # Every model that inherits `Sliceable` (models.base): its layer names say its widths.
    MODELS = ("Sliceable",)

    @dataclass(kw_only=True)
    class Config(Sliced.Config):
        name: str = "FjORD"
        model_rates: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
        assignment: Literal["dynamic", "fix"] = "fix"
        scale: bool = False
        static_norm: bool = False
        mask: bool = False
        distill: bool = False
        alpha: Annotated[float, Range(low=0, high=1)] = 1.0
        temperature: Annotated[float, Range(low=0, low_open=True)] = 1.0
        join_ratio: float = 0.1
        # Keep each client's optimizer state between its rounds while its width stays
        # the same (the paper and code start it fresh each round).
        keep_optimizer_state: bool = False

        def __post_init__(self) -> None:
            super().__post_init__()
            check(self)
            if list(self.model_rates) != sorted(set(self.model_rates)):
                raise ValueError("FjORD model_rates are increasing widths")
            if self.scale or self.static_norm or self.mask:
                raise ValueError("FjORD has no Scaler, static norm or label mask")

    @dataclass(kw_only=True)
    class Client(Sliced.Client):
        distill: bool = False
        alpha: float = 1.0
        temperature: float = 1.0
        configs: dict[float, Any] | None = None
        statistics: dict[float, dict[str, Tensor]] | None = None
        drawn: set[float] | None = None
        seed: int = 0
        own: float = 1.0
        dropout_cap: float = 0.0
        full: Any = None

        def fit(self, *, model: Any, **arguments: Any) -> float:
            """Every step: draw p, run the nested p-submodel on views of the local weights, and step."""
            optimizer = arguments["optimizer"]
            batches = arguments["batches"]
            epochs = arguments["epochs"]
            device = arguments["device"]
            loss_function = arguments["loss_function"]
            configs = self.configs or {}
            widths = tuple(sorted(configs))
            top = widths[-1]
            local = dict(model.named_parameters())
            submodels = {
                width: (
                    type(model)(config=config).to(device),
                    nested_grid(full=configs[top], sub=config),
                )
                for width, config in configs.items()
            }
            statistics = {
                width: {name: value.to(device) for name, value in stats.items()}
                for width, stats in (self.statistics or {}).items()
            }
            draw = random.Random(self.seed)
            self.drawn = set()
            total, count = 0.0, 0
            for _ in range(epochs):
                for batch in batches:
                    if not isinstance(batch, tuple):
                        raise ValueError(
                            "FjORD trains on plain (input, target) batches"
                        )
                    batch_x, batch_y = (tensor.to(device) for tensor in batch)
                    width = draw.choice(widths)
                    self.drawn.add(width)
                    optimizer.zero_grad(set_to_none=True)
                    if self.dropout_cap and width > self.own:
                        # FjORD + eFD: above the client's own tier, random dropout
                        # of min(cap, 1 - own / p) of every width of the p-submodel.
                        prediction = self.dropped(
                            model=model,
                            configs=configs,
                            local=local,
                            statistics=statistics.get(width, {}),
                            width=width,
                            step=draw.random(),
                            device=device,
                            batch_x=batch_x,
                        )
                    else:
                        prediction = _forward(
                            submodel=submodels[width],
                            tensors=local,
                            statistics=statistics.get(width, {}),
                            batch_x=batch_x,
                        )
                    loss = loss_function(prediction=prediction, target=batch_y)
                    if self.distill and width < top:
                        self.drawn.add(top)
                        teacher = _forward(
                            submodel=submodels[top],
                            tensors=local,
                            statistics=statistics.get(top, {}),
                            batch_x=batch_x,
                        )
                        loss = (
                            (1 - self.alpha) * loss
                            + self.alpha
                            * distillation(
                                student=prediction,
                                teacher=teacher,
                                temperature=self.temperature,
                            )
                            + loss_function(prediction=teacher, target=batch_y)
                        )
                    loss.backward()
                    optimizer.step()
                    total += float(loss.detach()) * len(batch_y)
                    count += len(batch_y)
            self.statistics = {
                width: {name: value.detach().cpu() for name, value in stats.items()}
                for width, stats in statistics.items()
                if width in self.drawn
            }
            return total / max(count, 1)

        def dropped(
            self,
            *,
            model: Any,
            configs: dict[float, Any],
            local: dict[str, Tensor],
            statistics: dict[str, Tensor],
            width: float,
            step: float,
            device: Any,
            batch_x: Tensor,
        ) -> Tensor:
            """The p-submodel with a random fraction of every width dropped for this step."""
            top = max(configs)
            kept = width * (1 - min(self.dropout_cap, 1 - self.own / width))
            # A plain field (no closure), so the client pickles for remote workers.
            config = _First(config=Sliced.Config()).submodel_config(
                config=self.full, rate=kept
            )
            prefix = nested_grid(full=configs[top], sub=configs[width])
            subset = nested_grid(
                full=configs[width], sub=config, seed=f"{self.seed}:{step}"
            )
            grid = {
                name: [
                    outer[inner]
                    for outer, inner in zip(prefix[name], axes, strict=True)
                ]
                for name, axes in subset.items()
            }
            sliced = {
                name: _take(
                    tensor=value,
                    axes=[index.to(value.device) for index in subset[name]],
                )
                for name, value in statistics.items()
            }
            module = type(model)(config=config).to(device)
            prediction = _forward(
                submodel=(module, grid),
                tensors=local,
                statistics=sliced,
                batch_x=batch_x,
            )
            # Write the dropped pass's batch-norm statistics back into the p set.
            with torch.no_grad():
                for name, value in sliced.items():
                    if value.ndim == 0:
                        statistics[name].copy_(value)
                    else:
                        statistics[name][
                            torch.meshgrid(
                                *[index.to(value.device) for index in subset[name]],
                                indexing="ij",
                            )
                        ] = value
            return prediction

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: FjORD.Config = config
        self.norms: dict[float, dict[str, Tensor]] = {}
        self.pending: tuple[Any, dict[float, dict[str, Tensor]]] = (None, {})
        self.trainer: Any = None

    def keeps_optimizer(self) -> bool:
        """Kept only on request: nested first positions keep the moments in place."""
        return self.config.keep_optimizer_state

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        """Ordered Dropout keeps the first `keep` positions."""
        return torch.arange(keep)

    def setup(self, *, experiment: Any) -> None:
        super().setup(experiment=experiment)
        if (
            self.config.distill
            and getattr(experiment.model, "head", "") != "Classification"
        ):
            raise ValueError("FjORD distill is defined on class probabilities")

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        """The p_max submodel and, for every width up to p_max, its own batch-norm statistics."""
        message = super().build_downlink(
            global_params=global_params, client_id=client_id
        )
        if not self.norms:
            # Every width starts from the global model's statistics.
            self.norms = {
                width: {
                    name: value.clone()
                    for name, value in global_params.items()
                    if name.endswith(_STATISTICS)
                }
                for width in self.config.model_rates
            }
        tensors = dict(message.tensors)
        top = message.scalars["model_rate"]
        for width in self.config.model_rates:
            if width > top or not self.norms[width]:
                continue
            grid = nested_grid(
                full=self.model_config,
                sub=self.submodel_config(config=self.model_config, rate=width),
            )
            for name, value in self.norms[width].items():
                tensors[f"{name}@{width}"] = _take(tensor=value, axes=grid[name])
        return replace(message, tensors=tensors)

    def client_update(self, *, worker: Any, job: Job) -> Result:
        if job.operation == STATISTICS:
            return super().client_update(worker=worker, job=job)
        statistics: dict[float, dict[str, Tensor]] = {}
        tensors = {}
        for key, value in job.downlink.tensors.items():
            if "@" in key:
                name, width = key.rsplit("@", 1)
                statistics.setdefault(float(width), {})[name] = value.clone()
            else:
                tensors[key] = value
        self.pending = (
            worker.client_experiment(client_id=job.client_id).model,
            statistics,
        )
        result = super().client_update(
            worker=worker,
            job=replace(job, downlink=replace(job.downlink, tensors=tensors)),
        )
        uplink = dict(result.uplink.tensors)
        for width, stats in (self.trainer.statistics or {}).items():
            for name, value in stats.items():
                uplink[f"{name}@{width}"] = value
        # The run checkpoints the strategy's state: keep no client between jobs.
        self.trainer = None
        self.pending = (None, {})
        return replace(result, uplink=replace(result.uplink, tensors=uplink))

    def client_for(
        self, *, rate: float, scaled: tuple[str, ...], labels: tuple[int, ...], job: Job
    ) -> Any:
        full, statistics = self.pending
        self.trainer = self.Client(
            rate=rate,
            scaled=scaled,
            labels=labels,
            distill=self.config.distill,
            alpha=self.config.alpha,
            temperature=self.config.temperature,
            configs={
                width: self.submodel_config(config=full, rate=width)
                for width in self.config.model_rates
                if width <= rate
            },
            statistics=statistics,
            seed=job.seed,
        )
        return self.trainer

    def uplink_scalars(
        self, *, tensors: dict[str, Tensor], train_samples: int
    ) -> dict[str, float]:
        """The client's train sample count, its weight in the server's average (WA)."""
        return {"train_samples": float(train_samples)}

    def uplink_weight(self, *, message: Message) -> float:
        return message.scalars["train_samples"]

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Weighted per-element mean; each width's statistics averaged over the clients that trained it."""
        merged = super().aggregate(uplinks=uplinks, global_params=global_params)
        for width, stats in self.norms.items():
            grid = nested_grid(
                full=self.model_config,
                sub=self.submodel_config(config=self.model_config, rate=width),
            )
            for name, value in stats.items():
                held = [
                    message.tensors[f"{name}@{width}"]
                    for message in uplinks
                    if f"{name}@{width}" in message.tensors
                ]
                if not held:
                    continue
                mean = torch.stack([tensor.to(torch.float64) for tensor in held]).mean(
                    0
                )
                if value.ndim == 0:
                    stats[name] = mean.round().to(value.dtype)
                    continue
                updated = value.clone()
                updated[torch.meshgrid(*grid[name], indexing="ij")] = mean.to(
                    value.dtype
                )
                stats[name] = updated
        for name, value in self.norms.get(max(self.config.model_rates), {}).items():
            merged[name] = value.clone()
        return merged


def _take(*, tensor: Tensor, axes: list[Tensor]) -> Tensor:
    """The elements of `tensor` at the per-axis positions `axes`."""
    for axis, index in enumerate(axes):
        if len(index) != tensor.shape[axis]:
            tensor = tensor.index_select(axis, index)
    return tensor.contiguous()


def _forward(
    *,
    submodel: tuple[nn.Module, dict[str, list[Tensor]]],
    tensors: dict[str, Tensor],
    statistics: dict[str, Tensor],
    batch_x: Tensor,
) -> Tensor:
    """The p-submodel's output: its weights index the local weights, so gradients reach them."""
    module, grid = submodel
    weights = {
        name: _take(
            tensor=tensors[name],
            axes=[index.to(tensors[name].device) for index in grid[name]],
        )
        for name in grid
        if name in tensors
    }
    module.train()
    return functional_call(
        module, {**weights, **statistics}, kwargs={"batch_x": batch_x}, strict=False
    )


def distillation(*, student: Tensor, teacher: Tensor, temperature: float) -> Tensor:
    """T^2 KL(softmax(teacher / T) || softmax(student / T)), summed over classes and averaged over the batch."""
    return (
        functional.kl_div(
            functional.log_softmax(student / temperature, dim=-1),
            functional.log_softmax(teacher / temperature, dim=-1),
            reduction="batchmean",
            log_target=True,
        )
        * temperature**2
    )
