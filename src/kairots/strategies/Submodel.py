"""Physical-submodel branch of `PartialTraining`: each client trains a smaller copy of the global architecture.

The width axis is implemented: hidden widths shrink.

A client at model rate r builds the model with d_model and d_ff (`EmbeddingDimensions`) at ceil(r * width).
The server compares global and submodel shapes and slices every axis that differs.
Parameter names and modules say when an axis is not a plain width (conventions.md, Layer names).
Attention `query`, `key`, `value` outputs and the `output` input are [heads, head width]: every head keeps its first positions.
A linear layer under `head` reading k * d_model flattened inputs reads [k, d_model], or [d_model, k] when it sets `width_major`.
Each axis belongs to one width field: the per-head width in attention (`head/<heads>`), `d_ff` or `d_model`.
An axis is `d_ff` by its size, or by sitting inside `feedforward` when d_ff equals d_model; every other axis is `d_model`.
Leaves choose the kept positions of each field in `indices`: first (HeteroFL) or random (FederatedDropout).
`indices` is a function of the round, client and field, so every tensor reading or writing a width keeps the same positions.
The downlink and uplink carry only the submodel, plus the 4-byte rate.
The server's per-element mean over holders comes from `PartialTraining`; this branch supplies the `grid`.
With `scale`, a Scaler divides by r the output of every layer whose output width shrank, in training only.
`assignment` "dynamic" draws each selected client's rate from `model_rates` by `proportions` every round.
"fix" gives consecutive client blocks fixed rates in the same proportions.
Rates are relative to the configured model, which is the global model.
Each round is independent: the optimizer starts fresh, so a client whose width changes never loads mismatched state.
Evaluation scores the global model."""

import bisect
import itertools
import math
import random
import re
from dataclasses import dataclass, fields, replace
from typing import Any, Literal

import torch
from torch import Tensor, nn

from kairots.models.base import EmbeddingDimensions
from kairots.registry import get
from kairots.runtime.contracts import Job, Message, Result
from kairots.strategies.base import Strategy
from kairots.strategies.PartialTraining import PartialTraining

_SCALED = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Embedding)


class Submodel(PartialTraining):
    ABSTRACT = True

    @dataclass(kw_only=True)
    class Config(PartialTraining.Config):
        name: str = "Submodel"
        model_rates: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125, 0.0625)
        proportions: tuple[float, ...] = ()
        assignment: Literal["dynamic", "fix"] = "dynamic"
        scale: bool = True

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
        rate: float
        scaled: tuple[str, ...]

        def fit(self, *, model: Any, **arguments: Any) -> float:
            """Fit with the Scaler on the `scaled` modules' outputs."""
            handles = [
                model.get_submodule(name).register_forward_hook(self.scaler)
                for name in self.scaled
            ]
            try:
                return super().fit(model=model, **arguments)
            finally:
                for handle in handles:
                    handle.remove()

        def scaler(  # positional: forward-hook signature.
            self, module: nn.Module, arguments: Any, output: Tensor
        ) -> Tensor:
            return output / self.rate if module.training else output

    def __init__(self, *, config: Config) -> None:
        self.config = config
        self.rates: dict[int, float] = {}
        self.fixed: dict[int, float] = {}
        self.layouts: nn.Module | None = None
        self.draw_seed = ""
        self.shapes: dict[float, dict[str, torch.Size]] = {}

    def setup(self, *, experiment: Any) -> None:
        self.model_config = experiment.model
        self.layouts = _meta(config=experiment.model)

    def submodel_config(self, *, config: Any, rate: float) -> Any:
        """The model config with every width shrunk to ceil(rate * width)."""
        if not isinstance(config, EmbeddingDimensions.Config):
            raise ValueError(f"{config.name} has no d_model/d_ff widths to shrink")
        widths = {
            field.name: math.ceil(rate * getattr(config, field.name))
            for field in fields(EmbeddingDimensions.Config)
            if field.name != "name"
        }
        for field in _HEADS:
            heads = getattr(config, field, 1)
            if widths["d_model"] % heads:
                raise ValueError(
                    f"rate {rate}: d_model {widths['d_model']} does not divide "
                    f"into {heads} attention heads ({field})"
                )
        return replace(config, **widths)

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        selected = super().select_clients(
            client_ids=client_ids, current_iteration=current_iteration, seed=seed
        )
        self.draw_seed = f"{seed}:{current_iteration}"
        levels = self.config.model_rates
        weights = self.config.proportions or (1.0,) * len(levels)
        if self.config.assignment == "dynamic":
            draw = random.Random(f"{seed}:model_rate")
            self.rates = {c: draw.choices(levels, weights)[0] for c in selected}
            return selected
        if not self.fixed:
            # Consecutive blocks of clients, sized by the proportions.
            bounds = list(itertools.accumulate(w / sum(weights) for w in weights))
            ordered = sorted(client_ids)
            self.fixed = {
                c: levels[
                    min(
                        bisect.bisect_right(bounds, (position + 0.5) / len(ordered)),
                        len(levels) - 1,
                    )
                ]
                for position, c in enumerate(ordered)
            }
        self.rates = {c: self.fixed[c] for c in selected}
        return selected

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        """The `keep` kept positions, sorted, of width `field` (size `width`) for this client this round."""
        raise NotImplementedError

    def grid(
        self, *, name: str, full: torch.Size, sub: torch.Size, client_id: int
    ) -> list[Tensor]:
        """Per axis, the global positions the submodel tensor holds."""
        assert self.layouts is not None
        layout = _layout(model=self.layouts, name=name)
        axes = []
        for axis, (size, keep) in enumerate(zip(full, sub, strict=True)):
            if size == keep:
                axes.append(torch.arange(size))
                continue
            outer, inner, field, expected = layout.get(
                axis,
                (
                    1,
                    1,
                    *_field(config=self.model_config, name=name, axis=axis, size=size),
                ),
            )
            if size % (outer * inner) or keep % (outer * inner):
                raise ValueError(f"{name} axis {axis} breaks its layout")
            width, kept = size // (outer * inner), keep // (outer * inner)
            if width != expected:
                raise ValueError(
                    f"{name} axis {axis} has {width} positions, not {field} ({expected})"
                )
            picked = self.indices(
                field=field, width=width, keep=kept, client_id=client_id
            )
            axes.append(
                (
                    (torch.arange(outer)[:, None, None] * width + picked[None, :, None])
                    * inner
                    + torch.arange(inner)[None, None, :]
                ).flatten()
            )
        return axes

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        rate = self.rates[client_id]
        if rate not in self.shapes:
            sub = _meta(
                config=self.submodel_config(config=self.model_config, rate=rate)
            )
            self.shapes[rate] = {k: v.shape for k, v in sub.state_dict().items()}
        tensors = {}
        for name, value in global_params.items():
            tensor = value
            for axis, index in enumerate(
                self.grid(
                    name=name,
                    full=value.shape,
                    sub=self.shapes[rate][name],
                    client_id=client_id,
                )
            ):
                if len(index) != value.shape[axis]:
                    tensor = tensor.index_select(axis, index)
            tensors[name] = tensor.contiguous()
        return Message(
            sender="server",
            receiver=f"client:{client_id}",
            tensors=tensors,
            scalars={"model_rate": rate},
        )

    def client_update(self, *, worker: Any, job: Job) -> Result:
        rate = job.downlink.scalars["model_rate"]
        config = worker.client_experiment(client_id=job.client_id).model
        sub_config = self.submodel_config(config=config, rate=rate)
        scaled: tuple[str, ...] = ()
        if self.config.scale and rate < 1:
            full = _meta(config=config).state_dict()
            scaled = tuple(
                name
                for name, module in _meta(config=sub_config).named_modules()
                if isinstance(module, _SCALED)
                and module.weight.shape[0] != full[f"{name}.weight"].shape[0]
            )
        # Every round is independent: the optimizer starts fresh and is not kept.
        result: Result = worker.update(
            job=replace(job, state=replace(job.state, optimizer_state={})),
            client=self.Client(rate=rate, scaled=scaled),
            model_config=sub_config,
        )
        return replace(result, state=replace(result.state, optimizer_state={}))


_ATTENTION = re.compile(r"(?:^|\.)(?:self_|cross_)?attention\.")
_HEAD = re.compile(r"(?:^|\.)head\.")


_FEEDFORWARD = re.compile(r"(?:^|\.)feedforward\.(expand|contract)\.(weight|bias)$")
# Head-count fields: one for every attention, or one per stack (Informer).
_HEADS = ("attention_heads", "encoder_heads", "decoder_heads")


def _field(*, config: Any, name: str, axis: int, size: int) -> tuple[str, int]:
    """The width field of a plain axis and its size: d_ff by size, or by the feed-forward name when d_ff == d_model."""
    match = _FEEDFORWARD.search(name)
    if match and axis == (0 if match.group(1) == "expand" else 1):
        return "d_ff", config.d_ff
    if size == config.d_ff != config.d_model:
        return "d_ff", config.d_ff
    return "d_model", config.d_model


def _heads(*, config: Any, name: str) -> int:
    """The head count of the attention holding `name`: `attention_heads`, else its stack's."""
    if hasattr(config, "attention_heads"):
        return config.attention_heads
    stack = "decoder" if "decoder" in name.split(".") else "encoder"
    return getattr(config, f"{stack}_heads")


def _layout(*, model: nn.Module, name: str) -> dict[int, tuple[int, int, str, int]]:
    """{axis: (outer, inner, field, width)} of parameter `name`: the axis is [outer, width, inner], sliced on width.

    Unlisted axes are plain widths of `_field`."""
    config: Any = model.config
    module = model.get_submodule(name.rpartition(".")[0])
    leaf = name.rpartition(".")[0].rpartition(".")[2]
    if _ATTENTION.search(name) and isinstance(module, nn.Linear):
        heads = _heads(config=config, name=name)
        layout = (heads, 1, f"head/{heads}", config.d_model // heads)
        if leaf in ("query", "key", "value"):
            return {0: layout}
        if leaf == "output" and name.endswith(".weight"):
            return {1: layout}
    # Only task layers flatten tokens; a feed-forward `contract` reading d_ff is a plain width.
    if (
        _HEAD.search(name)
        and isinstance(module, nn.Linear)
        and name.endswith(".weight")
    ):
        flattened, width = module.in_features, config.d_model
        if flattened != width and flattened % width == 0:
            tokens = flattened // width
            return {
                1: (1, tokens, "d_model", width)
                if getattr(module, "width_major", False)
                else (tokens, 1, "d_model", width)
            }
    return {}


def _meta(*, config: Any) -> nn.Module:
    """The model's structure without memory, for shapes and layouts."""
    with torch.device("meta"):
        return get(category="models", name=config.name)(config=config)
