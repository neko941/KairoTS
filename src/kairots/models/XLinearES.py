"""XLinear's ES ablation: forecast from the gated endogenous embedding alone.

Title: XLinear: A Lightweight and Accurate MLP-Based Model for Long-Term Time Series Forecasting with Exogenous Inputs
Authors: Chen et al.
Venue: AAAI Conference on Artificial Intelligence, 2026
DOI: 10.1609/aaai.v40i24.39121
Preprint: arXiv:2601.09237v1
Code: https://github.com/Zaiwen/XLinear/tree/8398e656e945da84a79e8b2f64af8f3f68842e19
ID: 8057
Family: Model > MLP > Gated
Tasks: Forecasting

The paper's "using only the endogenous sequence" (Ablation Study, Table 7).
There is no global token and no variate-wise gating module, so no exogenous input reaches the forecast.
The time-wise gate reads the `d_model` embedding and the head maps it to the horizon (official code: models/XLinear_ES.py).
`variate_hidden` and `variate_dropout` are unused.
"""

from dataclasses import dataclass

from torch import Tensor

from kairots.layers.GatedTokens import Gate, GatedTokens, gate_activation


class XLinearES(GatedTokens):
    GROUP = "MLP > Gated"
    TASKS = ("Forecasting",)
    COVARIATES = ("past",)
    REQUIRES = {"task.calendar": ((),)}
    HEAD_PARTS = 1

    @dataclass(kw_only=True)
    class Config(GatedTokens.Config):
        name: str = "XLinearES"

    def _build_gates(self, *, config: GatedTokens.Config) -> None:
        self.temporal_gate = Gate(
            width=config.d_model,
            hidden=config.temporal_hidden,
            dropout=config.temporal_dropout,
            activation=gate_activation(config=config),
        )

    def _encode(self, *, embedded: Tensor) -> Tensor:
        return self.temporal_gate(embedded[:, -self.endogenous :])
