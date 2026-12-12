"""Forecast with closed-form regression on features from normalized windows.

Title: An Analysis of Linear Time Series Forecasting Models
Authors: Toner and Darlow
Venue: International Conference on Machine Learning, 2024
DOI: none
Preprint: arXiv:2403.14587v2
Code: https://github.com/sir-lab/linear-forecasting/tree/9abf0db2b73ff27ebdaf8b852d9eca0fed660b71
ID: 439
Family: Model > Linear
Tasks: Forecasting
Published: https://proceedings.mlr.press/v235/toner24a.html
OpenReview: https://openreview.net/forum?id=xl82CcbYaT

The paper is published, so the defaults follow it; the official code fills the channel mode and subsampling.
The plain least-squares row of the same paper is the `OLS` model; both share the solver and options of `layers/LeastSquares.py`.

- OLS+IN (Table 2): `normalization: "instance"`, the RLinear model class.
  Each window's context mean is subtracted from its context and target.
  The context standard deviation `sqrt(var + 1e-5)` is appended as a feature, and there is no intercept.
- OLS+IN+Reg (published Table 3): OLS+IN with Ridge strength `ridge` (the paper's lambda; 25000 on ETTh, 500 elsewhere).
- `normalization: "mean"` is the appendix closed form of the NLinear class: mean-subtracted windows with a free intercept.
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from kairots.layers.LeastSquares import LeastSquares

EPSILON = 1e-5


class OLSIN(LeastSquares):
    GROUP = "Linear"
    TASKS = ("Forecasting",)
    STRATEGIES = ("LocalOnly", "Centralized")
    REQUIRES = {"learner.name": ("Estimator",)}

    @dataclass(kw_only=True)
    class Config(LeastSquares.Config):
        name: str = "OLSIN"
        normalization: Literal["instance", "mean"] = "instance"

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.normalization not in ("instance", "mean"):
                raise ValueError("OLSIN normalization is instance or mean")

    def __init__(self, *, config: Config) -> None:
        self.normalization = config.normalization
        super().__init__(config=config)

    def _extra_features(self) -> int:
        return int(self.normalization == "instance")

    def _intercept(self) -> bool:
        return self.normalization == "mean"

    def _features(self, *, windows: Tensor) -> tuple[Tensor, Tensor]:
        mean = windows.mean(dim=-1, keepdim=True)
        windows = windows - mean
        if self.normalization == "instance":
            deviation = torch.sqrt(
                windows.var(dim=-1, keepdim=True, unbiased=False) + EPSILON
            )
            windows = torch.cat([windows, deviation], dim=-1)
        return windows, mean
