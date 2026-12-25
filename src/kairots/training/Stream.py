"""Streaming regime: every round brings new windows, which are forecast before they are learned.

The train split is a stream in time order.
After the first `skip` windows, which are left out, round 0 brings `first` windows and every later round the next `step`.
A client forecasts the new windows with the model it starts the round from, and only then trains.
It trains on the newest `history` windows released so far.

The errors of those forecasts are reported in the data's own units as `stream_rmse`, `stream_mae` and `stream_mse`.
`stream_rmse` and `stream_mae` are computed per window, then averaged over windows and clients.
`summary.json` averages the last `scored_rounds` rounds under `stream`.
Validation and test windows play no part in the stream and are scored as usual.
"""

from dataclasses import dataclass
from typing import Annotated, Any

from kairots.limits import Range, check
from kairots.runtime.contracts import ClientState
from kairots.training.Offline import Offline


class Stream(Offline):
    GROUP = "Online"
    TASKS = ("Forecasting",)
    REQUIRES = {"task.name": ("Forecasting",), "groups": ((),)}

    @dataclass(kw_only=True)
    class Config(Offline.Config):
        name: str = "Stream"
        # Windows before the stream, for example to pretrain on.
        skip: Annotated[int, Range(low=0)] = 0
        first: Annotated[int, Range(low=1)] = 1
        step: Annotated[int, Range(low=1)] = 1
        # Newest windows an update trains on; 0 keeps every released window.
        history: Annotated[int, Range(low=0)] = 1
        # Last rounds averaged in `summary.json`; 0 averages all.
        scored_rounds: Annotated[int, Range(low=0)] = 0

        def __post_init__(self) -> None:
            check(self)

    config: Config

    def arriving(self, *, windows: list[Any], current_iteration: int) -> list[Any]:
        config = self.config
        end = config.skip + config.first + current_iteration * config.step
        if end > len(windows):
            raise ValueError(
                f"the stream has {len(windows)} windows and round {current_iteration} "
                f"needs {end}; lower strategy.iterations"
            )
        return windows[end - (config.step if current_iteration else config.first) : end]

    def select(
        self,
        *,
        windows: list[Any],
        current_iteration: int,
        iterations: int,
        num_classes: int | None,
        state: ClientState,
        seed: int,
    ) -> list[Any]:
        config = self.config
        end = config.skip + config.first + current_iteration * config.step
        first = (
            max(config.skip, end - config.history) if config.history else config.skip
        )
        return windows[first:end]
