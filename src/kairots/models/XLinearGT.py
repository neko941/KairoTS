"""XLinear's GT ablation: forecast from the gated global tokens alone.

Title: XLinear: A Lightweight and Accurate MLP-Based Model for Long-Term Time Series Forecasting with Exogenous Inputs
Authors: Chen et al.
Venue: AAAI Conference on Artificial Intelligence, 2026
DOI: 10.1609/aaai.v40i24.39121
Preprint: arXiv:2601.09237v1
Code: https://github.com/Zaiwen/XLinear/tree/8398e656e945da84a79e8b2f64af8f3f68842e19
ID: 8057
Family: Model > MLP
Tasks: Forecasting

The paper's "using only the global tokens" (Ablation Study, Table 7).
Both gating modules run as in `XLinear` and the head maps each `d_model` token to the horizon.

`reference` matters only with exogenous inputs, where the paper and the official code differ:

- `"paper"` keeps XLinear's backbone: one token per endogenous variable and a variate-wise gate over `[exogenous, tokens]`.
- `"code"` is models/XLinear_GT.py: every variate is endogenous as in multivariate forecasting, and only the targets are returned and scored.
"""

from dataclasses import dataclass
from typing import Literal

from torch import Tensor

from kairots.layers.GatedTokens import GatedTokens


class XLinearGT(GatedTokens):
    GROUP = "MLP"
    TASKS = ("Forecasting",)
    COVARIATES = ("past",)
    REQUIRES = {"task.calendar": ((),)}
    HEAD_PARTS = 1

    @dataclass(kw_only=True)
    class Config(GatedTokens.Config):
        name: str = "XLinearGT"
        reference: Literal["paper", "code"] = "paper"

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.reference not in ("paper", "code"):
                raise ValueError("XLinearGT reference is paper or code")

    def _endogenous(self, *, config: GatedTokens.Config) -> int:
        assert isinstance(config, XLinearGT.Config)
        if config.reference == "code":
            return config.input_channels
        return config.output_channels

    def _encode(self, *, embedded: Tensor) -> Tensor:
        return self._gate(embedded=embedded)[1]
