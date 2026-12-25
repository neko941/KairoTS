"""Imputation: reconstruct values hidden from a window, scored only where hidden.

The split gives target windows (`input_length = 0`, `output_length = L`).
`prepare` hides a random `mask_ratio` of the observed positions:

- model input: the window with hidden and natively missing positions set to 0;
- target: the true value at hidden positions and NaN elsewhere.
  Losses and metrics score hidden positions only.
  A non-finite target is unscored.

`segment_length` above 0 hides runs of steps in place of single points, each channel on its own.
Hidden runs have geometric lengths with this mean.
Kept runs have the mean length that leaves `mask_ratio` of the steps hidden.

Training masks continue the job's generator (fresh each batch).
Scoring masks restart from `seed` for every client and evaluation.
Validation and test therefore always hide the same positions."""

from dataclasses import dataclass
from typing import Annotated

import torch
from torch import Tensor

from kairots.limits import Range, check


@dataclass(kw_only=True)
class Imputation:
    GROUP = "Imputation"
    HEAD = "Forecasting"
    RECONSTRUCTS = True
    LOSS = "MSE"
    METRICS = ("MAE",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "Imputation"
        mask_ratio: Annotated[
            float, Range(low=0.0, low_open=True, high=1.0, high_open=True)
        ] = 0.25
        segment_length: Annotated[float, Range(low=0.0)] = 0.0
        seed: int = 0

        def __post_init__(self) -> None:
            check(self)
            shortest = max(1.0, self.mask_ratio / (1.0 - self.mask_ratio))
            if 0.0 < self.segment_length < shortest:
                raise ValueError(
                    f"{self.name} segment_length must be 0 or at least {shortest:g} "
                    "for this mask_ratio"
                )

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def prepare(
        self,
        *,
        batch_x: Tensor,
        batch_y: Tensor,
        output_length: int,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        if generator is None:
            raise ValueError("Imputation needs a generator to draw masks")
        observed = batch_y.isfinite()
        # Masks are drawn per batch in window order, so a fixed seed fixes
        # them only for a given batch size; key them on window positions if scores
        # must not depend on batch_size.
        hidden = self._draw(shape=batch_y.shape, generator=generator) & observed
        if not hidden.any():
            # A draw that hides nothing hides one observed position instead.
            positions = observed.flatten().nonzero().flatten()
            if not len(positions):
                raise ValueError("Imputation batch has no observed positions")
            choice = torch.randint(len(positions), (1,), generator=generator)
            hidden = hidden.flatten()
            hidden[positions[choice]] = True
            hidden = hidden.view(batch_y.shape)
        model_input = torch.where(hidden | ~observed, 0.0, batch_y)
        target = torch.where(hidden, batch_y, torch.nan)
        return model_input, target

    def _draw(self, *, shape: torch.Size, generator: torch.Generator) -> Tensor:
        """Which positions of [batch, length, channels] to hide."""
        ratio, mean = self.config.mask_ratio, self.config.segment_length
        draws = torch.rand(shape, generator=generator)
        if not mean:
            return draws < ratio
        # A two-state chain: a hidden run ends with probability 1 / mean per step.
        hidden_ends, kept_ends = 1.0 / mean, ratio / (1.0 - ratio) / mean
        state = draws[:, 0] < ratio
        steps = [state]
        for draw in draws[:, 1:].unbind(1):
            ends = torch.where(state, hidden_ends, kept_ends)
            state = state ^ (draw < ends)
            steps.append(state)
        return torch.stack(steps, dim=1)
