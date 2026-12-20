"""Train depth-cut submodels whose per-stage classifiers distill from each other.

Title: DepthFL: Depthwise Federated Learning for Heterogeneous Clients
Authors: Kim et al.
Venue: International Conference on Learning Representations, 2023
DOI: none
Preprint: none
Code: none
ID: none
Family: Heterogeneous > PartialTraining > Sliced
Tasks: Classification, Masked language modeling
OpenReview: https://openreview.net/forum?id=pf8RIZTMU58

The global model is the CNN with a classifier after every block (`exits` 0..n-2 and the final classifier), as DepthFL's deeply supervised ConvNet.
A client of depth d_k trains the first d_k blocks and their d_k classifiers, W_g[:d_k] (Sec. 3.1); widths never shrink.
`depths` are the levels (a-d), `proportions` their client shares and `assignment` "fix" (default) or "dynamic".
"Maximum" is `depths` (4,).
The local loss is Eq. 1: every classifier's cross-entropy plus 1/(d_k - 1) times the KL divergence of each classifier from each other one.
`distill` false drops the KL term (Table 4).
`feddyn` (default) adds FedDyn's dynamic regularization (Eq. 2, alpha 0.1).
Each client keeps its linear-penalty state at full shape and updates only its slice.
The server keeps h, updates it over the clients holding each slice, and subtracts h / alpha from the averaged weights and biases (Eq. 3).
`feddyn` false is the DepthFL (FedAvg) ablation.
Every slice is averaged, unweighted, over the clients whose depth holds it.
The global model scores the ensemble of all classifiers: set the CNN's `inference` to "ensemble" (Sec. 3.2).

The paper leaves four details to its code; they follow the first author's Flower baseline (adap/flower, baselines/depthfl).
- The bottleneck head: the CNN's `exit_head` "bottleneck".
- The KL teacher p_j is detached, at temperature 1.
- The ensemble averages logits.
- The "consistency rampup" of Table 13 weighs the KL term by exp(-5 (1 - t / R)^2) up to round R (`rampup`, 300); 0 turns it off.
The dynamic draw is uniform over `depths` (unstated in the paper).

Not implemented: the masked-language-model Transformer experiment and the KD-sim study (Sec. 4.4).
"""

import math
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

import torch
from torch import Tensor
from torch.nn import functional

from kairots.limits import Range, check
from kairots.runtime.contracts import Job, Message
from kairots.strategies.Sliced import Sliced


class DepthFL(Sliced):
    GROUP = "Federated"
    TASKS = ("Classification",)
    # The deeply supervised ConvNet: a CNN with a classifier after every block.
    MODELS = ("CNN",)

    @dataclass(kw_only=True)
    class Config(Sliced.Config):
        name: str = "DepthFL"
        model_rates: tuple[float, ...] = (1.0,)
        depths: tuple[int, ...] = (1, 2, 3, 4)
        assignment: Literal["dynamic", "fix"] = "fix"
        scale: bool = False
        static_norm: bool = False
        mask: bool = False
        distill: bool = True
        rampup: Annotated[int, Range(low=0)] = 300
        feddyn: bool = True
        alpha: Annotated[float, Range(low=0, low_open=True)] = 0.1
        join_ratio: float = 0.1

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.model_rates != (1.0,):
                raise ValueError("DepthFL keeps every width: model_rates is (1.0,)")
            if not self.depths or min(self.depths) < 1:
                raise ValueError("DepthFL depths are positive block counts")
            if self.proportions and len(self.proportions) != len(self.depths):
                raise ValueError("DepthFL proportions are one per depth")
            if self.scale or self.static_norm or self.mask:
                raise ValueError("DepthFL has no Scaler, static norm or label mask")
            check(self)

    @dataclass(kw_only=True)
    class Client(Sliced.Client):
        distill: bool = True
        weight: float = 1.0
        feddyn: bool = False
        alpha: float = 0.1
        gradient: dict[str, Tensor] | None = None

        def fit(self, *, model: Any, **arguments: Any) -> float:
            """Eq. 1 on every batch, with FedDyn's linear and quadratic penalties (Eq. 2)."""
            optimizer = arguments["optimizer"]
            batches = arguments["batches"]
            epochs = arguments["epochs"]
            device = arguments["device"]
            loss_function = arguments["loss_function"]
            reference_parameters = arguments["reference_parameters"]
            start = {
                name: reference_parameters[name].detach().to(device)
                for name, _ in model.named_parameters()
            }
            gradient = {
                name: value.to(device) for name, value in (self.gradient or {}).items()
            }
            model.train()
            total, count = 0.0, 0
            for _ in range(epochs):
                for batch in batches:
                    if not isinstance(batch, tuple):
                        raise ValueError(
                            "DepthFL trains on plain (input, target) batches"
                        )
                    batch_x, batch_y = (tensor.to(device) for tensor in batch)
                    optimizer.zero_grad(set_to_none=True)
                    scores = model.exit_scores(batch_x=batch_x)
                    loss = objective(
                        scores=scores,
                        target=batch_y,
                        loss_function=loss_function,
                        weight=self.weight if self.distill else 0.0,
                    )
                    if self.feddyn:
                        for name, parameter in model.named_parameters():
                            if name in gradient:
                                loss = loss - (gradient[name] * parameter).sum()
                            loss = (
                                loss
                                + self.alpha
                                / 2
                                * ((parameter - start[name]) ** 2).sum()
                            )
                    loss.backward()
                    optimizer.step()
                    total += float(loss.detach()) * len(batch_y)
                    count += len(batch_y)
            if self.feddyn:
                # grad L_k[:d_k] <- grad L_k[:d_k] - alpha (theta_k^{t+1} - theta^t).
                # Slices of blocks deeper than this client's keep their state.
                self.gradient = {
                    **(self.gradient or {}),
                    **{
                        name: (
                            gradient.get(name, torch.zeros_like(parameter))
                            - self.alpha * (parameter.detach() - start[name])
                        ).cpu()
                        for name, parameter in model.named_parameters()
                    },
                }
            return total / max(count, 1)

        def state_extra(self) -> dict[str, Any]:
            return {"gradient": self.gradient} if self.feddyn else {}

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: DepthFL.Config = config
        self.depths: dict[int, int] = {}
        self.clients = 0
        self.current_iteration = 0
        self.h: dict[str, Tensor] = {}

    def setup(self, *, experiment: Any) -> None:
        super().setup(experiment=experiment)
        model = experiment.model
        blocks = len(model.hidden_sizes)
        if tuple(model.exits) != tuple(range(blocks - 1)):
            raise ValueError(
                "DepthFL needs a CNN with an exit after every block but the last"
            )
        if max(self.config.depths) > blocks:
            raise ValueError("DepthFL depths cannot exceed the CNN's blocks")

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        return torch.arange(keep)

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        self.clients = len(client_ids)
        self.current_iteration = current_iteration
        selected, levels = self.select_levels(
            count=len(self.config.depths),
            proportions=self.config.proportions,
            assignment=self.config.assignment,
            client_ids=client_ids,
            current_iteration=current_iteration,
            seed=seed,
        )
        self.depths = {c: self.config.depths[levels[c]] for c in selected}
        self.rates = {c: 1.0 for c in selected}
        return selected

    def level_scalars(self, *, client_id: int) -> dict[str, float]:
        return {
            "model_rate": 1.0,
            "depth": float(self.depths[client_id]),
            "round": float(self.current_iteration),
        }

    def level_config(self, *, config: Any, scalars: dict[str, float]) -> Any:
        depth = int(scalars["depth"])
        return replace(config, depth=0 if depth == len(config.hidden_sizes) else depth)

    def client_for(
        self, *, rate: float, scaled: tuple[str, ...], labels: tuple[int, ...], job: Job
    ) -> Any:
        rampup = self.config.rampup
        progress = min(job.downlink.scalars["round"], rampup) / rampup if rampup else 1
        return self.Client(
            rate=rate,
            scaled=scaled,
            labels=labels,
            distill=self.config.distill,
            weight=math.exp(-5.0 * (1.0 - progress) ** 2),
            feddyn=self.config.feddyn,
            alpha=self.config.alpha,
            gradient=job.state.extra.get("gradient"),
        )

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Each slice averaged over its holders; FedDyn updates h and corrects weights and biases (Eq. 3)."""
        merged = super().aggregate(uplinks=uplinks, global_params=global_params)
        if not self.config.feddyn:
            return merged
        alpha = self.config.alpha
        for name, value in global_params.items():
            holders = sum(name in message.tensors for message in uplinks)
            if not holders or not value.is_floating_point():
                continue
            h = self.h.get(name, torch.zeros_like(value))
            h = h - alpha * holders * (merged[name] - value) / self.clients
            self.h[name] = h
            if name.rpartition(".")[2] in ("weight", "bias"):
                merged[name] = merged[name] - h / alpha
        return merged


def objective(
    *, scores: list[Tensor], target: Tensor, loss_function: Any, weight: float
) -> Tensor:
    """Eq. 1: every classifier's loss plus weight / (d - 1) times its KL from each other classifier (teacher detached)."""
    loss = sum(
        (loss_function(prediction=score, target=target) for score in scores),
        torch.zeros((), device=target.device),
    )
    if weight and len(scores) > 1:
        for student_index, student in enumerate(scores):
            for teacher_index, teacher in enumerate(scores):
                if student_index != teacher_index:
                    loss = loss + weight / (len(scores) - 1) * functional.kl_div(
                        functional.log_softmax(student, dim=-1),
                        functional.log_softmax(teacher.detach(), dim=-1),
                        reduction="batchmean",
                        log_target=True,
                    )
    return loss
