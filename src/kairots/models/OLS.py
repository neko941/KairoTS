"""OLS: ordinary least squares, the original closed-form linear forecaster.

Each forecast step is a linear function of the raw look-back window plus a free intercept, solved in closed form.
This is the plain "OLS" row of Toner and Darlow (ICML 2024, PMLR v235; arXiv:2403.14587v2), Table 2.
Their instance-normalized variant, OLS+IN, is the separate `OLSIN` model.

Reference: sir-lab/linear-forecasting@9abf0db2b73ff27ebdaf8b852d9eca0fed660b71, `model.py` (`instance_norm=False`).
The official script fits Ridge 1e-5 for stability (`ridge`) and pools channels except on Weather (`individual`).
It keeps 1,000,000 rows on Electricity and Traffic (`max_train_samples`, the official `max_train_N`).
The solver and its options are `layers/LeastSquares.py`."""

from dataclasses import dataclass

from kairots.layers.LeastSquares import LeastSquares


class OLS(LeastSquares):
    GROUP = "Linear"
    TASKS = ("Forecasting",)
    STRATEGIES = ("LocalOnly", "Centralized")
    REQUIRES = {"learner.name": ("Estimator",)}

    @dataclass(kw_only=True)
    class Config(LeastSquares.Config):
        name: str = "OLS"
