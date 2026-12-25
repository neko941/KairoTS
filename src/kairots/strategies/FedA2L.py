"""Adaptive layer-wise learning rates for decentralized training.

Title: FedA2L: Adaptive layer-wise learning rate adjustment in decentralized federated learning
Authors: Vo et al.
Venue: Future Generation Computer Systems, 2027
DOI: 10.1016/j.future.2026.108743
Preprint: arXiv:2608.09208v1
Code: none
ID: 3174
Family: Decentralized
Tasks: Classification
OpenReview: https://openreview.net/forum?id=rv3JMrctsS

.. rubric:: What

FedA2L adapts each layer's learning rate from local weight divergence and gossip consensus.
It follows Vo et al. (2027), [FedA2L](https://doi.org/10.1016/j.future.2026.108743).

.. rubric:: Source

See the authors' [FedA2L implementation](https://github.com/nclabteam/FedA2L).
See the [FedA2L paper](https://arxiv.org/abs/2608.09208).

.. rubric:: Config fields

`topology` selects the gossip graph.
`swin`, `tuning_interval`, and `start_tuning` control the sliding window and warm-up.
`kt` controls decay.
`learning_rate_lower_bound` and `learning_rate_upper_bound` clamp adapted rates.

.. rubric:: Notes

The strategy requires the Gradient learner and keeps per-client metric histories in local state.
"""

from dataclasses import dataclass, replace
from math import exp, log, sqrt, tanh
from typing import Annotated, Any

import torch
from torch import Tensor, nn

from kairots.limits import Range, check
from kairots.registry import get
from kairots.runtime.contracts import ClientState
from kairots.strategies.Decentralized import Decentralized


class FedA2L(Decentralized):
    GROUP = "Decentralized"
    TASKS = ("Forecasting", "Classification")
    REQUIRES = {"learner.name": ("Gradient",)}

    @dataclass(kw_only=True)
    class Config(Decentralized.Config):
        name: str = "FedA2L"
        learning_rate_upper_bound: float = 0.02
        learning_rate_lower_bound: Annotated[float, Range(low=0, low_open=True)] = (
            0.0001
        )
        # The scores divide by a window's deviation, so it holds two rounds or more.
        swin: Annotated[int, Range(low=2)] = 5
        tuning_interval: Annotated[int, Range(low=1)] = 1
        # The metrics start in round 2, so round 4 is the first with two of them.
        start_tuning: Annotated[int, Range(low=3)] = 10
        kt: Annotated[float, Range(low=0)] = 0.1

        def __post_init__(self) -> None:
            if self.learning_rate_upper_bound < self.learning_rate_lower_bound:
                raise ValueError("FedA2L learning-rate bounds are invalid")
            check(self)

    @dataclass(kw_only=True)
    class Client(Decentralized.Client):
        settings: Any
        state: ClientState
        learning_rate: float = 0.0
        feda2l: dict[str, Any] | None = None

        def build_optimizer(self, *, learner: Any, model: nn.Module) -> Any:
            self.learning_rate = learner.config.learning_rate
            layers = {
                name
                for name, module in model.named_modules()
                if isinstance(module, nn.Module) and "weight" in module._parameters
            }
            deep = len(layers) > 10
            assigned: set[int] = set()
            groups = []
            for name, module in model.named_modules():
                if name not in layers:
                    continue
                parameters = [
                    parameter
                    for parameter in module.parameters()
                    if id(parameter) not in assigned
                ]
                if parameters:
                    rate = self.learning_rate
                    if deep:
                        rate *= self.settings.kt * (0.5 if "bn" in name.lower() else 1)
                    groups.append(
                        {
                            "params": parameters,
                            "lr": rate,
                            "base_learning_rate": self.learning_rate,
                            "name": name,
                        }
                    )
                    assigned.update(map(id, parameters))
            optimizer_type = get(
                category="optimizers", name=learner.config.optimizer.name
            )
            return optimizer_type(config=learner.config.optimizer).build(
                parameters=groups,
                learning_rate=self.learning_rate,
                fused=learner.config.fused_optimizer,
            )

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
            loss = super().fit(
                learner=learner,
                model=model,
                optimizer=optimizer,
                batches=batches,
                epochs=epochs,
                device=device,
                loss_function=loss_function,
                reference_parameters=reference_parameters,
            )
            reference = reference_parameters
            wds = {}
            with torch.no_grad():
                for name, module in model.named_modules():
                    weight = module._parameters.get("weight")
                    key = f"{name}.weight" if name else "weight"
                    if weight is not None and key in reference:
                        before = reference[key].to(weight.device)
                        wds[name] = float(
                            (
                                torch.norm(weight.detach() - before)
                                / torch.norm(before + 1e-8)
                            ).item()
                        )
            self.feda2l = {**(self.state.extra.get("feda2l", {})), "wds": wds}
            return loss

        def state_extra(self) -> dict[str, Any]:
            return {} if self.feda2l is None else {"feda2l": self.feda2l}

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: FedA2L.Config = config

    def client_update(self, *, worker: Any, job: Any) -> Any:
        return worker.update(
            job=job, client=self.Client(settings=self.config, state=job.state)
        )

    def exchange(self, *, results: list[Any]) -> list[Any]:
        snapshots = {
            result.operation_id[1]: result.state.model_state for result in results
        }
        messages = super().exchange(results=results)
        for result in results:
            client_id = result.operation_id[1]
            old = snapshots[client_id]
            new = result.state.model_state
            metrics = result.state.extra.get("feda2l", {})
            wds = metrics.get("wds", {})
            history = metrics.get("history", {})
            round_index = result.operation_id[0] + 1
            tuning = (
                round_index > self.config.start_tuning
                and round_index % self.config.tuning_interval == 0
            )
            count = metrics.get("tuning_count", 0)
            rates = {}
            consensus = {}
            for name in wds:
                key = f"{name}.weight" if name else "weight"
                if key not in old or key not in new:
                    continue
                difference = (old[key] - new[key]).abs()
                crs = float((difference < 1e-3).float().mean().item())
                values = history.setdefault(name, {"wds": [], "crs": []})
                consensus[name] = crs
                groups = result.state.optimizer_state.get("param_groups", [])
                group = next(
                    (item for item in groups if item.get("name") == name), None
                )
                if group is None:
                    continue
                if tuning and round_index > 1:
                    window_wds = values["wds"][-self.config.swin :]
                    window_crs = values["crs"][-self.config.swin :]
                    scores = []
                    for window in (window_wds, window_crs):
                        values_tensor = torch.tensor(window, dtype=torch.float64)
                        scores.append(
                            float(
                                (values_tensor[-1] - values_tensor.mean())
                                / (values_tensor.std() + 1e-6)
                            )
                        )
                    ratio = 0.6 * exp(scores[0]) + 0.4 * exp(scores[1])
                    base = self._base_learning_rate(result=result)
                    rate = (
                        base * (1 + tanh(log(ratio))) / sqrt(1 + self.config.kt * count)
                    )
                    group["lr"] = min(
                        self.config.learning_rate_upper_bound,
                        max(self.config.learning_rate_lower_bound, rate),
                    )
                rates[name] = group["lr"]
            if round_index > 1:
                for name, crs in consensus.items():
                    history[name]["wds"].append(wds[name])
                    history[name]["crs"].append(crs)
            metrics["history"] = history
            metrics["tuning_count"] = count + int(tuning and round_index > 1)
            metrics["learning_rates"] = rates
            result.state = replace(
                result.state, extra={**result.state.extra, "feda2l": metrics}
            )
        return messages

    @staticmethod
    def _base_learning_rate(*, result: Any) -> float:
        groups = result.state.optimizer_state.get("param_groups", [])
        if not groups:
            return 0.0
        return float(groups[0].get("base_learning_rate", groups[0]["lr"]))
