"""Gate each series over its embedding with a learnable global token, then gate the tokens across variates.

Title: XLinear: A Lightweight and Accurate MLP-Based Model for Long-Term Time Series Forecasting with Exogenous Inputs
Authors: Chen et al.
Venue: AAAI Conference on Artificial Intelligence, 2026
DOI: 10.1609/aaai.v40i24.39121
Preprint: arXiv:2601.09237v1
Code: https://github.com/Zaiwen/XLinear/tree/8398e656e945da84a79e8b2f64af8f3f68842e19
ID: 8057
Family: Model > MLP > Gated
Tasks: Forecasting

The paper is published, so it decides; the official code fills what it leaves open.
`task.target_channels` names the endogenous variables and every other channel is an exogenous input observed up to the forecast origin.
Without it every variable is both endogenous and exogenous (the paper's multivariate forecasting).

- Every window is instance-normalized and the forecast is rescaled with the endogenous statistics (Embedding; `use_normalization` is `usenorm`).
- One linear layer embeds each variate's history in `d_model` (Eq. 2), followed by `embedding_dropout`.
- The time-wise gating module reads `[embedding, global token]` of each endogenous variable (Eqs. 3-4; `temporal_hidden`, `temporal_dropout`).
- The variate-wise gating module reads `[exogenous embeddings, global tokens]` across variates (Eqs. 5-6; `variate_hidden`, `variate_dropout`).
- It is `exogenous + endogenous` wide, which is twice the channel count in multivariate forecasting.
- One head maps `[gated embedding, gated token]` of each endogenous variable to the horizon (Eq. 7; `head_dropout`).
- The tokens start at one (official code: models/XLinear.py).
- `activation` replaces the sigmoid of both gating modules (arXiv Appendix D); Swish is `x * sigmoid(x)` and Softmax runs over the gate's own axis.
- The defaults are those of the official `run_longExp.py`; every paper run sets its widths.

These points differ from the official code:

- It expects the target last; KairoTS puts the targets first and moves them last before the backbone.
- It supports one endogenous variable with exogenous inputs; the paper's equations, and this model, allow several.
- Its training loop runs the first epoch at 1/25 of the rate, against the paper's formula, which the configs follow.
- Its loaders drop the last short test batch; KairoTS scores every window.
"""

from dataclasses import dataclass

from kairots.layers.GatedTokens import GatedTokens


class XLinear(GatedTokens):
    GROUP = "MLP > Gated"
    TASKS = ("Forecasting",)
    COVARIATES = ("past",)
    # Exogenous values stop at the forecast origin; there is no known-future input.
    REQUIRES = {"task.calendar": ((),)}

    @dataclass(kw_only=True)
    class Config(GatedTokens.Config):
        name: str = "XLinear"
