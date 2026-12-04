"""Physical-submodel branch of `PartialTraining`: each client trains a smaller copy of the global architecture.

The width axis is implemented: hidden widths shrink.

A client at model rate r builds the model with d_model and d_ff (`EmbeddingDimensions`) at ceil(r * width).
A model with `hidden_sizes` instead shrinks each to ceil(r * width), and its `width_layout` says which axes each width is on.
With attention heads, d_model is heads * ceil(r * d_model / heads): every head keeps ceil(r * head width) positions.
The server compares global and submodel shapes and slices every axis that differs.
Parameter names and modules say when an axis is not a plain width (conventions.md, Layer names).
Attention `query`, `key`, `value` outputs and the `output` input are [heads, head width]: every head keeps its first positions.
A linear layer under `head` reading k * d_model flattened inputs reads [k, d_model], or [d_model, k] when it sets `width_major`.
Each axis belongs to one width field: the per-head width in attention (`head/<heads>`), `d_ff` or `d_model`.
An axis is `d_ff` by its size, or by sitting inside `feedforward` when d_ff equals d_model; every other axis is `d_model`.
Leaves choose the kept positions of each field in `indices`: first (HeteroFL) or random (FederatedDropout).
`indices` is a function of the round, client and field, so every tensor reading or writing a width keeps the same positions.
d_model is the residual stream, one field for every layer.
d_ff and per-head widths are one field per feed-forward or attention block (`d_ff@<block>`), so per-layer choices (FedGSE, Federated Dropout) differ by layer.
The downlink and uplink carry only the submodel, plus the 4-byte rate.
The server's per-element mean over holders comes from `PartialTraining`; this branch supplies the `grid`.
With `scale`, a Scaler divides by r the output of every layer whose output width shrank, in training only.
`assignment` "dynamic" draws each selected client's rate from `model_rates` by `proportions` every round.
"fix" gives consecutive client blocks fixed rates in the same proportions.
Rates are relative to the configured model, which is the global model.
Each round is independent: the optimizer starts fresh, so a client whose width changes never loads mismatched state.
`static_norm` is HeteroFL's static batch normalization (Sec. 3).
After each aggregation, every training client runs the global model on its train windows and returns its batch-norm statistics, cumulative over batches.
The server replaces the averaged running statistics with their sample-weighted mean.
`mask` is the label mask of the HeteroFL and FedRolex official code (control `mask` 1), for classification.
In training, a client zeroes the logits of the labels missing from its train windows.
Its classifier rows for those labels are not held: the server averages each row over the clients holding its label.
Evaluation scores the global model."""

import math
import re
from dataclasses import dataclass, fields, replace
from typing import Any, cast

import torch
from torch import Tensor, nn

from kairots.models.base import EmbeddingDimensions
from kairots.runtime.contracts import Job, Message, Result
from kairots.strategies.PartialTraining import STATISTICS, PartialTraining, _meta
from kairots.strategies.PartialTraining import _classifier as _classifier

_SCALED = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Embedding)


class Sliced(PartialTraining):
    ABSTRACT = True

    @dataclass(kw_only=True)
    class Config(PartialTraining.WidthConfig):
        name: str = "Sliced"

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
        if hasattr(config, "hidden_sizes"):
            return replace(
                config,
                hidden_sizes=tuple(math.ceil(rate * h) for h in config.hidden_sizes),
            )
        if not isinstance(config, EmbeddingDimensions.Config):
            raise ValueError(f"{config.name} has no d_model/d_ff widths to shrink")
        widths = {
            field.name: math.ceil(rate * getattr(config, field.name))
            for field in fields(EmbeddingDimensions.Config)
            if field.name != "name"
        }
        # Every head keeps ceil(rate * head width) positions, so d_model rounds up to a
        # multiple of the head count; equal to ceil(rate * d_model) when that divides.
        heads = math.lcm(*(getattr(config, field, 1) for field in _HEADS))
        widths["d_model"] = heads * math.ceil(rate * config.d_model / heads)
        return replace(config, **widths)

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        return self.select_width_clients(
            config=self.config,
            client_ids=client_ids,
            current_iteration=current_iteration,
            seed=seed,
        )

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
            outer, inner, field, expected = (
                layout[axis]
                if axis in layout
                else (
                    1,
                    1,
                    *_field(config=self.model_config, name=name, axis=axis, size=size),
                )
            )
            field = _scoped(name=name, field=field)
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
        if job.operation == STATISTICS:
            return self.statistics(worker=worker, job=job)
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
        labels = self.labels(worker=worker, job=job) if self.config.mask else ()
        # Every round is independent: the optimizer starts fresh and is not kept.
        result: Result = worker.update(
            job=replace(job, state=replace(job.state, optimizer_state={})),
            client=self.Client(rate=rate, scaled=scaled, labels=labels),
            model_config=sub_config,
        )
        state = replace(result.state, optimizer_state={})
        if not labels:
            return replace(result, state=state)
        tensors = dict(result.uplink.tensors)
        self.mask_classifier(tensors=tensors, config=sub_config, labels=labels)
        return replace(
            result, state=state, uplink=replace(result.uplink, tensors=tensors)
        )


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


_BLOCK = re.compile(r"(?:^|\.)(?:self_|cross_)?(?:attention|feedforward)\.")


def _scoped(*, name: str, field: str) -> str:
    """`field` of `name`'s attention or feed-forward block; d_model, and widths outside such blocks, stay one field."""
    blocks = list(_BLOCK.finditer(name))
    if field == "d_model" or not blocks:
        return field
    return f"{field}@{name[: blocks[-1].end() - 1].lstrip('.')}"


def _heads(*, config: Any, name: str) -> int:
    """The head count of the attention holding `name`: `attention_heads`, else its stack's."""
    if hasattr(config, "attention_heads"):
        return config.attention_heads
    stack = "decoder" if "decoder" in name.split(".") else "encoder"
    return getattr(config, f"{stack}_heads")


def _layout(*, model: nn.Module, name: str) -> dict[int, tuple[int, int, str, int]]:
    """{axis: (outer, inner, field, width)} of parameter `name`: the axis is [outer, width, inner], sliced on width.

    Unlisted axes are plain widths of `_field`; a model with `width_layout` names its own widths."""
    width_layout = getattr(model, "width_layout", None)
    if callable(width_layout):
        return cast(dict[int, tuple[int, int, str, int]], width_layout(name=name))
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
