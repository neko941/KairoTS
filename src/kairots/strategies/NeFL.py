"""Train nested width and depth submodels with per-submodel step sizes and norms.

Title: NeFL: Nested Model Scaling for Federated Learning with System Heterogeneous Clients
Authors: Kang et al.
Venue: IEEE Transactions on Mobile Computing, 2025
DOI: 10.1109/TMC.2025.3549600
Preprint: arXiv:2308.07761v3
Code: https://github.com/honggkang/nested-federated-learning/tree/7a969136ffdde1d4a3a10cdf6864e8e5bee04bee
ID: none
Family: Heterogeneous > PartialTraining > Sliced
Tasks: Classification

NeFL scales one global model into nested submodels by width, depth or both (NeFL-W, NeFL-D, NeFL-WD).
Width keeps the first ceil(gamma_W * K) units of every block (Sec. 3), as FjORD does.
`model_rates` are the channel fractions gamma_W; the default is the code's sqrt(gamma) for gamma = 0.2, ..., 1.
A width-only submodel then holds about gamma of the parameters.
Depth skips residual blocks: `submodel_layers` lists, per submodel, the Transformer encoder layers it keeps (empty keeps all).
Every kept block scales its residual branch by a learnable step size starting at 1, one for attention and one for the feed-forward (the ViT form).
Set the Transformer's `step_sizes`; `learnable_step` false keeps them at 1.
Clients sit in equal tiers of consecutive ids, as in the code.
Each round a tier-x client draws its submodel uniformly from tiers x - `flex` to x + `flex` (2 in the paper).

Step sizes and batch-norm layers are inconsistent parameters: the server keeps one copy per submodel (Sec. 3.2).
Each copy is averaged over the round's clients of that submodel, and a submodel nobody trained keeps its copy.
LayerNorm is consistent, as the paper sets for ViT.
Consistent parameters are averaged per width slice over the clients whose submodel holds them, by client count (NeFedAvg).
That is the unweighted per-element mean of `Sliced`; the global model keeps elements nobody trained.
Local training is plain cross-entropy, without distillation.
The global model is scored with the full submodel's step sizes and norms.

Adaptation: the KairoTS Transformer is post-norm, so a scaled branch enters LayerNorm(Y + s F(Y)); NeFL's ViT is pre-norm.
The CNN has no residual blocks, so it supports NeFL-W only.
"""

import random
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

import torch
from torch import Tensor, nn

from kairots.limits import Range, check
from kairots.runtime.contracts import Job, Message
from kairots.strategies.Sliced import Sliced, _meta, nested_grid

_GAMMAS = (0.2, 0.4, 0.6, 0.8, 1.0)


class NeFL(Sliced):
    GROUP = "Federated"
    TASKS = ("Classification",)
    # The CNN (width only) and the Transformer (width and depth, with step sizes).
    MODELS = ("CNN", "Transformer")

    @dataclass(kw_only=True)
    class Config(Sliced.Config):
        name: str = "NeFL"
        model_rates: tuple[float, ...] = tuple(gamma**0.5 for gamma in _GAMMAS)
        submodel_layers: tuple[tuple[int, ...], ...] = ()
        assignment: Literal["dynamic", "fix"] = "fix"
        flex: Annotated[int, Range(low=0)] = 2
        learnable_step: bool = True
        scale: bool = False
        static_norm: bool = False
        mask: bool = False
        join_ratio: float = 0.1

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.submodel_layers and len(self.submodel_layers) != len(
                self.model_rates
            ):
                raise ValueError("NeFL submodel_layers are one tuple per submodel")
            check(self)
            if self.scale or self.static_norm or self.mask:
                raise ValueError("NeFL has no Scaler, static norm or label mask")

    @dataclass(kw_only=True)
    class Client(Sliced.Client):
        frozen: tuple[str, ...] = ()

        def fit(self, *, model: Any, **arguments: Any) -> float:
            """Plain training; fixed step sizes take no gradient."""
            for name, parameter in model.named_parameters():
                if name in self.frozen:
                    parameter.requires_grad_(False)
            return super().fit(model=model, **arguments)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: NeFL.Config = config
        self.submodels: dict[int, int] = {}
        self.inconsistent: tuple[str, ...] = ()
        self.copies: dict[int, dict[str, Tensor]] = {}
        self.round_seed = ""

    def setup(self, *, experiment: Any) -> None:
        super().setup(experiment=experiment)
        model = experiment.model
        if self.config.submodel_layers:
            if not getattr(model, "step_sizes", False):
                raise ValueError(
                    "NeFL depth scaling needs the Transformer with step_sizes"
                )
            if any(
                not layers or max(layers) >= model.encoder_layers
                for layers in self.config.submodel_layers
            ):
                raise ValueError("NeFL submodel_layers name existing encoder layers")
        if (
            hasattr(model, "step_sizes")
            and self.config.learnable_step
            and not model.step_sizes
        ):
            raise ValueError("NeFL learnable_step needs the Transformer's step_sizes")
        norms = tuple(
            name
            for name, module in _meta(config=model).named_modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
        )
        self.inconsistent = tuple(
            name
            for name in _meta(config=model).state_dict()
            if name.endswith("_step") or name.rpartition(".")[0] in norms
        )

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        return torch.arange(keep)

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        count = len(self.config.model_rates)
        selected, tiers = self.select_levels(
            count=count,
            proportions=self.config.proportions,
            assignment=self.config.assignment,
            client_ids=client_ids,
            current_iteration=current_iteration,
            seed=seed,
        )
        flex = self.config.flex
        self.submodels = {}
        for client in selected:
            draw = random.Random(f"{seed}:{current_iteration}:{client}:submodel")
            tier = tiers[client]
            self.submodels[client] = draw.randint(
                max(0, tier - flex), min(count - 1, tier + flex)
            )
        self.rates = {c: self.config.model_rates[self.submodels[c]] for c in selected}
        return selected

    def level_scalars(self, *, client_id: int) -> dict[str, float]:
        return {
            "model_rate": self.rates[client_id],
            "submodel": float(self.submodels[client_id]),
        }

    def level_config(self, *, config: Any, scalars: dict[str, float]) -> Any:
        sub = self.submodel_config(config=config, rate=scalars["model_rate"])
        if self.config.submodel_layers:
            sub = replace(
                sub, kept_layers=self.config.submodel_layers[int(scalars["submodel"])]
            )
        return sub

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        """The submodel's consistent slice and its own step sizes and norms."""
        if not self.copies:
            self.copies = {
                index: {name: global_params[name].clone() for name in self.inconsistent}
                for index in range(len(self.config.model_rates))
            }
        own = self.copies[self.submodels[client_id]]
        return super().build_downlink(
            global_params={**global_params, **own}, client_id=client_id
        )

    def client_for(
        self, *, rate: float, scaled: tuple[str, ...], labels: tuple[int, ...], job: Job
    ) -> Any:
        frozen = (
            ()
            if self.config.learnable_step
            else tuple(name for name in job.downlink.tensors if name.endswith("_step"))
        )
        return self.Client(rate=rate, scaled=scaled, labels=labels, frozen=frozen)

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """NeFedAvg: consistent parameters per element over holders; each submodel's own copy over its clients."""
        consistent = [
            replace(
                message,
                tensors={
                    name: value
                    for name, value in message.tensors.items()
                    if name not in self.inconsistent
                },
            )
            for message in uplinks
        ]
        merged = super().aggregate(uplinks=consistent, global_params=global_params)
        for index, copy in self.copies.items():
            members = [
                message
                for message in uplinks
                if self.submodels.get(int(message.sender.split(":")[1])) == index
            ]
            if not members:
                continue
            grid = nested_grid(
                full=self.model_config,
                sub=self.level_config(
                    config=self.model_config,
                    scalars={
                        "model_rate": self.config.model_rates[index],
                        "submodel": float(index),
                    },
                ),
            )
            for name, value in copy.items():
                held = [m.tensors[name] for m in members if name in m.tensors]
                if not held:
                    continue
                mean = torch.stack([t.to(torch.float64) for t in held]).mean(0)
                if value.ndim == 0:
                    copy[name] = (
                        mean.round() if not value.is_floating_point() else mean
                    ).to(value.dtype)
                    continue
                updated = value.clone()
                updated[torch.meshgrid(*grid[name], indexing="ij")] = mean.to(
                    value.dtype
                )
                copy[name] = updated
        if self.copies:
            merged.update(
                {
                    name: value.clone()
                    for name, value in self.copies[
                        len(self.config.model_rates) - 1
                    ].items()
                }
            )
        return merged
