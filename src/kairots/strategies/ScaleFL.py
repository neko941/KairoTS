"""Split the model in width and depth with early exits that distill from the last one.

Title: ScaleFL: Resource-Adaptive Federated Learning With Heterogeneous Clients
Authors: Ilhan et al.
Venue: IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2023
DOI: 10.1109/CVPR52729.2023.02350
Preprint: none
Code: https://github.com/git-disl/scale-fl/tree/6da8f8c0464e20b373ce000bb1ab88edb440e900
ID: none
Family: Heterogeneous > PartialTraining > Sliced
Tasks: Classification

Each complexity level l keeps the blocks up to its exit (depth s_d) and the upper-left floor(s_w * D) of every width (Sec. 3.2).
The global model is the CNN with exit classifiers after the blocks in its `exits` (the 3-layer convolutional exit of Sec. 4).
Level l < L keeps the first l exits and the blocks up to the l-th one; level L is the whole model.
With `search` (the paper's procedure, Eq. 1), the levels' cost ratios are `budgets` (0.125, 0.25, 0.5, 1).
For each level the server picks, before training, the depth and width with the smallest gap between s_d and s_w.
Its parameter cost must lie within `tolerance` (0.1) of the budget.
Depths are the exit positions (s_d = blocks kept / blocks), widths a 0.01 grid.
Without `search`, `model_rates` are the widths and `depths` the exits kept per level (the code's vertical and horizontal ratios).
Clients split evenly over the levels (`assignment` "fix").
A level-l client trains Eq. 5: 1 / (l (l + 1)) * sum_i i (beta KL(y_i, y_l) + CE(y_i, y)), with beta 0.1 and tau 3.
The last exit y_l is the teacher, and, as in the code, its gradient is kept.
The server averages every element, unweighted, over the clients holding it (Eq. 2); others keep their value.
A client scores its level's last exit; the global model scores the final classifier (`inference` "last").

Where the official code differs, the paper is the default and the code is an option:
- The code divides by n (n + 1) / 2, twice the paper's normalization; not offered.
- `distill_after` 0.25 starts distillation after a quarter of the rounds, as the code does; the paper has no warm-up (0).
- `scale` puts the code's Scaler on every shrunk output; the paper has none (off).
- The code averages the KL over batch and classes (KLDivLoss "mean"); the paper's sum over classes is used.
- The code traces channel dependencies for its width indices; the CNN's widths are plain, so the upper-left block is exact.
Adaptation: the CNN keeps cumulative batch-norm statistics, averaged like any element; the paper turns statistics tracking off.

Confidence-based adaptive inference (Algorithm 4) is the CNN's `inference` "confident": a sample leaves at the first exit as sure as `exit_threshold`.
Not implemented: the BERT text exits.
"""

import math
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

import torch
from torch import Tensor
from torch.nn import functional

from kairots.limits import Range, check
from kairots.runtime.contracts import Job
from kairots.strategies.Sliced import Sliced, _meta


class ScaleFL(Sliced):
    GROUP = "Federated"
    TASKS = ("Classification",)
    # The CNN with early-exit classifiers (`exits`).
    MODELS = ("CNN",)

    @dataclass(kw_only=True)
    class Config(Sliced.Config):
        name: str = "ScaleFL"
        search: bool = True
        budgets: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0)
        tolerance: float = 0.1
        model_rates: tuple[float, ...] = (0.7, 0.7, 0.75, 1.0)
        depths: tuple[int, ...] = (1, 2, 3, 4)
        assignment: Literal["dynamic", "fix"] = "fix"
        beta: float = 0.1
        temperature: Annotated[float, Range(low=0, low_open=True)] = 3.0
        distill_after: Annotated[float, Range(low=0, high=1)] = 0.0
        scale: bool = False
        static_norm: bool = False
        mask: bool = False
        join_ratio: float = 0.1

        def __post_init__(self) -> None:
            super().__post_init__()
            if len(self.depths) != len(self.model_rates) or min(self.depths) < 1:
                raise ValueError(
                    "ScaleFL depths are positive exit counts, one per width"
                )
            if self.search and (
                not self.budgets or any(not 0 < r <= 1 for r in self.budgets)
            ):
                raise ValueError("ScaleFL budgets lie in (0, 1]")
            if self.proportions and len(self.proportions) != self.level_count():
                raise ValueError("ScaleFL proportions are one per level")
            check(self)
            if self.static_norm or self.mask:
                raise ValueError("ScaleFL has no static norm or label mask")

        def level_count(self) -> int:
            return len(self.budgets) if self.search else len(self.model_rates)

    @dataclass(kw_only=True)
    class Client(Sliced.Client):
        beta: float = 0.0
        temperature: float = 3.0

        def fit(self, *, model: Any, **arguments: Any) -> float:
            """Eq. 5 over the exits this level holds, with the Scaler when `scale` is on."""
            optimizer = arguments["optimizer"]
            batches = arguments["batches"]
            epochs = arguments["epochs"]
            device = arguments["device"]
            loss_function = arguments["loss_function"]
            handles = [
                model.get_submodule(name).register_forward_hook(self.scaler)
                for name in self.scaled
            ]
            model.train()
            total, count = 0.0, 0
            try:
                for _ in range(epochs):
                    for batch in batches:
                        if not isinstance(batch, tuple):
                            raise ValueError(
                                "ScaleFL trains on plain (input, target) batches"
                            )
                        batch_x, batch_y = (tensor.to(device) for tensor in batch)
                        optimizer.zero_grad(set_to_none=True)
                        loss = objective(
                            scores=model.exit_scores(batch_x=batch_x),
                            target=batch_y,
                            loss_function=loss_function,
                            beta=self.beta,
                            temperature=self.temperature,
                        )
                        loss.backward()
                        optimizer.step()
                        total += float(loss.detach()) * len(batch_y)
                        count += len(batch_y)
            finally:
                for handle in handles:
                    handle.remove()
            return total / max(count, 1)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: ScaleFL.Config = config
        self.splits: tuple[tuple[float, int], ...] = ()
        self.levels: dict[int, int] = {}
        self.iterations = 1
        self.current_iteration = 0

    def width(self, *, rate: float, size: float) -> int:
        """ScaleFL keeps floor(s_w * D) positions (Sec. 3.2), at least one."""
        return max(1, math.floor(rate * size + 1e-9))

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        """The upper-left block: the first `keep` positions."""
        return torch.arange(keep)

    def setup(self, *, experiment: Any) -> None:
        super().setup(experiment=experiment)
        self.iterations = experiment.strategy.iterations
        model = experiment.model
        exits = len(model.exits)
        if self.config.search:
            self.splits = self.search(config=model)
        else:
            self.splits = tuple(zip(self.config.model_rates, self.config.depths))
        if any(depth > exits + 1 for _, depth in self.splits):
            raise ValueError("a ScaleFL level keeps more exits than the CNN has")

    def search(self, *, config: Any) -> tuple[tuple[float, int], ...]:
        """Eq. 1: per budget, the (s_w, exits kept) with the most balanced s_d and s_w within the cost tolerance."""
        blocks = len(config.hidden_sizes)
        ends = (*[index + 1 for index in config.exits], blocks)
        full = _parameters(config=config)
        splits = []
        for budget in self.config.budgets:
            if budget == 1:
                splits.append((1.0, len(ends)))
                continue
            best: tuple[float, float, int] | None = None
            for kept, end in enumerate(ends, start=1):
                for step in range(1, 101):
                    rate = step / 100
                    cost = _parameters(
                        config=self.split_config(config=config, rate=rate, kept=kept)
                    )
                    if abs(cost / (budget * full) - 1) > self.config.tolerance:
                        continue
                    gap = abs(end / blocks - rate)
                    if best is None or gap < best[0]:
                        best = (gap, rate, kept)
            if best is None:
                raise ValueError(
                    f"no ScaleFL split costs {budget} of the model within the tolerance"
                )
            splits.append((best[1], best[2]))
        return tuple(splits)

    def split_config(self, *, config: Any, rate: float, kept: int) -> Any:
        """The level's model config: the first `kept` exits' blocks at width `rate`."""
        sub = self.submodel_config(config=config, rate=rate)
        if kept > len(config.exits):
            return sub
        return replace(sub, depth=config.exits[kept - 1] + 1)

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        self.current_iteration = current_iteration
        selected, self.levels = self.select_levels(
            count=len(self.splits),
            proportions=self.config.proportions,
            assignment=self.config.assignment,
            client_ids=client_ids,
            current_iteration=current_iteration,
            seed=seed,
        )
        self.rates = {c: self.splits[self.levels[c]][0] for c in selected}
        return selected

    def level_scalars(self, *, client_id: int) -> dict[str, float]:
        rate, kept = self.splits[self.levels[client_id]]
        return {
            "model_rate": rate,
            "exits": float(kept),
            "distill": float(
                self.current_iteration >= self.config.distill_after * self.iterations
            ),
        }

    def level_config(self, *, config: Any, scalars: dict[str, float]) -> Any:
        return self.split_config(
            config=config, rate=scalars["model_rate"], kept=int(scalars["exits"])
        )

    def client_for(
        self, *, rate: float, scaled: tuple[str, ...], labels: tuple[int, ...], job: Job
    ) -> Any:
        return self.Client(
            rate=rate,
            scaled=scaled,
            labels=labels,
            beta=self.config.beta * job.downlink.scalars["distill"],
            temperature=self.config.temperature,
        )


def objective(
    *,
    scores: list[Tensor],
    target: Tensor,
    loss_function: Any,
    beta: float,
    temperature: float,
) -> Tensor:
    """Eq. 5: 1 / (l (l + 1)) * sum_i i (beta KL(y_i, y_l) + CE(y_i, y)); the last exit is the teacher."""
    exits = len(scores)
    teacher = scores[-1]
    loss = torch.zeros((), device=target.device)
    for index, score in enumerate(scores, start=1):
        term = loss_function(prediction=score, target=target)
        if beta and index < exits:
            term = term + beta * temperature**2 * functional.kl_div(
                functional.log_softmax(score / temperature, dim=-1),
                functional.log_softmax(teacher / temperature, dim=-1),
                reduction="batchmean",
                log_target=True,
            )
        loss = loss + index * term
    return loss / (exits * (exits + 1))


def _parameters(*, config: Any) -> int:
    """The model's parameter count, ScaleFL's cost."""
    return sum(value.numel() for value in _meta(config=config).parameters())
