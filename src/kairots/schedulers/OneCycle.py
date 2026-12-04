"""Vary the learning rate over one or more scheduled cycles.

Title: Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates
Authors: Smith and Topin
Venue: Artificial Intelligence and Machine Learning for Multi-Domain Operations Applications, 2019
DOI: none
Preprint: arXiv:1708.07120
Code: none
ID: 3066850
Family: Scheduler
Tasks: Classification

One cycle is torch's `OneCycleLR` (cosine annealing, div factor 25, final div factor 1e4, momentum or Adam beta1 cycled between 0.95 and 0.85).
`cycle_lengths` and `cycle_scales` run several cycles back to back.
Each cycle takes its share of the steps and peaks at `maximum_rate` times its scale.
PatchTST's fine-tuning (Nie et al., ICLR 2023) is `cycle_lengths: [10, 20]` and `cycle_scales: [1.0, 0.5]`:
the head alone for 10 epochs, then the whole network for 20 at half the rate.
Pair it with the strategy's `frozen` and `frozen_rounds`.

`find_rate` replaces `maximum_rate` by the learning-rate finder of the PatchTST self-supervised code (`Learner.lr_finder`, `LRFinderCB`, `valley`).
Before the first step, it trains on successive batches at rates rising from `finder_start` to `finder_end` over `finder_steps` steps.
The rates rise exponentially, or linearly with `finder_mode: "linear"`.
It smooths the losses (beta 0.98) and stops after `finder_steps` + 1 batches or once the smoothed loss exceeds 4 times its best.
It suggests the rate a third and a sixth into the longest decreasing run of smoothed losses.
The model and optimizer are then restored, and the found rate is kept in the scheduler state, so resumed runs keep it.
"""

import copy
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Literal

from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


@dataclass(kw_only=True)
class OneCycle:
    STEP_PER_BATCH = True

    @dataclass(kw_only=True)
    class Config:
        name: str = "OneCycle"
        maximum_rate: float = 0.01
        # Share of the steps spent raising the rate (torch `pct_start`).
        warmup_fraction: float = 0.3
        # Relative lengths and peak-rate scales of cycles run back to back.
        cycle_lengths: tuple[int, ...] = (1,)
        cycle_scales: tuple[float, ...] = (1.0,)
        find_rate: bool = False
        finder_start: float = 1e-7
        finder_end: float = 10.0
        finder_steps: int = 100
        finder_mode: Literal["exp", "linear"] = "exp"

        def __post_init__(self) -> None:
            if self.maximum_rate <= 0:
                raise ValueError("OneCycle maximum_rate must be positive")
            if not 0.0 < self.warmup_fraction < 1.0:
                raise ValueError("OneCycle warmup_fraction lies in (0, 1)")
            if not self.cycle_lengths or len(self.cycle_lengths) != len(
                self.cycle_scales
            ):
                raise ValueError("OneCycle needs one scale per cycle length")
            if min(self.cycle_lengths) < 1 or min(self.cycle_scales) <= 0:
                raise ValueError("OneCycle cycle lengths and scales must be positive")
            if self.finder_steps < 2 or not 0 < self.finder_start < self.finder_end:
                raise ValueError(
                    "OneCycle finder needs 2+ steps from a positive start up to its end"
                )
            if self.finder_mode not in ("exp", "linear"):
                raise ValueError("OneCycle finder_mode is exp or linear")

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def build(self, *, optimizer: Optimizer, iterations: int) -> "_Cycles":
        if iterations < len(self.config.cycle_lengths):
            raise ValueError("OneCycle needs at least one optimizer step per cycle")
        return _Cycles(optimizer=optimizer, iterations=iterations, config=self.config)


class _Cycles(LRScheduler):
    def __init__(
        self, *, optimizer: Optimizer, iterations: int, config: OneCycle.Config
    ) -> None:
        total = sum(config.cycle_lengths)
        ends = [
            iterations * length // total for length in accumulate(config.cycle_lengths)
        ]
        self.starts = [0, *ends[:-1]]
        self.ends = ends
        self.config = config
        self.rate = config.maximum_rate
        self.use_beta1 = "betas" in optimizer.defaults
        super().__init__(optimizer)

    def state_dict(self) -> dict[str, Any]:
        # The config is rebuilt from the run's config; the state holds plain values (and the found rate).
        return {
            key: value for key, value in super().state_dict().items() if key != "config"
        }

    def get_lr(self) -> list[float]:  # type: ignore[override]
        return self._rates(step=self.last_epoch)

    def _rates(self, *, step: int) -> list[float]:
        """torch OneCycleLR.get_lr for the cycle holding `step`; it also sets momentum or beta1."""
        cycle = max(
            index
            for index, start in enumerate(self.starts)
            if start <= step or index == 0
        )
        local, steps = step - self.starts[cycle], self.ends[cycle] - self.starts[cycle]
        peak = self.rate * self.config.cycle_scales[cycle]
        initial = peak / 25.0
        phases = (
            (float(self.config.warmup_fraction * steps) - 1, initial, peak, 0.95, 0.85),
            (steps - 1, peak, initial / 1e4, 0.85, 0.95),
        )
        warm = local <= phases[0][0]
        end, start_rate, end_rate, start_momentum, end_momentum = phases[
            0 if warm else 1
        ]
        begin = 0.0 if warm else phases[0][0]
        share = (local - begin) / (end - begin)
        rate = _cosine(start=start_rate, end=end_rate, share=share)
        momentum = _cosine(start=start_momentum, end=end_momentum, share=share)
        for group in self.optimizer.param_groups:
            if self.use_beta1:
                group["betas"] = (momentum, *group["betas"][1:])
            elif "momentum" in group:
                group["momentum"] = momentum
        return [rate for _ in self.optimizer.param_groups]

    def find(
        self,
        *,
        model: nn.Module,
        batches: Iterable[Any],
        train_step: Callable[[Any], float],
    ) -> None:
        """Run the official learning-rate finder and peak at its suggestion (no-op unless `find_rate`)."""
        config = self.config
        if not config.find_rate:
            return
        model_state = copy.deepcopy(model.state_dict())
        optimizer_state = copy.deepcopy(self.optimizer.state_dict())

        def sweep(*, step: int) -> float:
            share = step / (config.finder_steps - 1)
            if config.finder_mode == "exp":
                return (
                    config.finder_start
                    * (config.finder_end / config.finder_start) ** share
                )
            return config.finder_start + share * (
                config.finder_end - config.finder_start
            )

        def set_rate(*, rate: float) -> None:
            for group in self.optimizer.param_groups:
                group["lr"] = rate

        # The official finder runs on a fresh optimizer, before any cycled momentum.
        for group in self.optimizer.param_groups:
            for key in ("betas", "momentum"):
                if key in group:
                    group[key] = self.optimizer.defaults[key]

        rates: list[float] = []
        losses: list[float] = []
        best, average, iteration = math.inf, 0.0, 0
        set_rate(rate=sweep(step=1))
        while iteration <= config.finder_steps:
            seen = iteration
            for batch in batches:
                loss = train_step(batch)
                iteration += 1
                set_rate(rate=sweep(step=iteration + 1))
                rates.append(sweep(step=iteration + 1))
                average = 0.98 * average + 0.02 * loss
                smoothed = average / (1 - 0.98**iteration)
                losses.append(smoothed)
                best = min(best, smoothed)
                if smoothed > 4 * best or iteration > config.finder_steps:
                    iteration = config.finder_steps + 1
                    break
            if iteration == seen:
                raise ValueError("OneCycle find_rate needs training batches")
        model.load_state_dict(model_state)
        self.optimizer.load_state_dict(optimizer_state)
        self.rate = valley(rates=rates, losses=losses)
        found = self._rates(step=self.last_epoch)
        for group, rate in zip(self.optimizer.param_groups, found, strict=True):
            group["lr"] = rate
        self._last_lr = list(found)


def valley(*, rates: list[float], losses: list[float]) -> float:
    """Official `valley`: the rate a third plus a sixth into the longest decreasing run of losses."""
    count = len(losses)
    run = [1] * count
    first, last = 0, 0
    for index in range(1, count):
        for earlier in range(index):
            if losses[index] < losses[earlier] and run[index] < run[earlier] + 1:
                run[index] = run[earlier] + 1
            if run[last] < run[index]:
                last = index
                first = last - run[last]
    sections = (last - first) / 3
    return float(rates[first + int(sections) + int(sections / 2)])


def _cosine(*, start: float, end: float, share: float) -> float:
    return end + (start - end) / 2.0 * (math.cos(math.pi * share) + 1)
