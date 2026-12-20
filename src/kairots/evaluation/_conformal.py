"""Shared scalar conformal settings and validation/test stream lifecycle."""

from dataclasses import dataclass
from typing import Annotated, Any, Callable, Literal

import torch
from torch import Tensor, nn

from kairots.evaluation.Frozen import Frozen
from kairots.limits import Range, check


class _Conformal(Frozen):
    @dataclass(kw_only=True)
    class Config(Frozen.Config):
        miscoverage: Annotated[
            float, Range(low=0, high=1, low_open=True, high_open=True, finite=True)
        ] = 0.1
        score: Literal["absolute", "cqr"] = "absolute"

        def __post_init__(self) -> None:
            super().__post_init__()
            check(self)

    def evaluate_calibrated_stream(
        self,
        *,
        phase: str,
        model: nn.Module,
        clients: list[tuple[Tensor, dict[str, list[tuple[int, int]]]]],
        parameters: list[dict[str, Tensor]] | None,
        scales: list[tuple[Tensor, Tensor]] | None,
        models: list[nn.Module] | None,
        experiments: list[Any] | None,
        experiment: Any,
        view: Any,
        task: Any,
        device: torch.device,
        validate_scope: Callable[[], None],
        reset_stream: Callable[[], None],
        has_calibration: Callable[[], bool],
        summarize: Callable[..., tuple[dict[str, float], list[dict[str, float]]]],
    ) -> tuple[dict[str, float], list[dict[str, float]]]:
        arguments = {
            "model": model,
            "clients": clients,
            "parameters": parameters,
            "scales": scales,
            "models": models,
            "experiments": experiments,
            "experiment": experiment,
            "view": view,
            "task": task,
            "device": device,
        }
        if phase != "test":
            return Frozen.evaluate(self, phase=phase, **arguments)
        validate_scope()
        if not clients[0][1]["validation"]:
            raise ValueError("test evaluation requires held-out validation windows")
        if not clients[0][1]["test"]:
            raise ValueError("test evaluation requires test windows")
        reset_stream()
        self.mode = "calibration"
        try:
            Frozen.evaluate(self, phase="validation", **arguments)
            if not has_calibration():
                raise ValueError("validation produced no calibration scores")
            self.mode = "test"
            metrics, rows = Frozen.evaluate(self, phase="test", **arguments)
            return summarize(metrics=metrics, rows=rows)
        finally:
            self.mode = None
