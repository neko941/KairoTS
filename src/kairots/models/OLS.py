"""Forecast with a closed-form linear projection of the look-back window.

Title: An Analysis of Linear Time Series Forecasting Models
Authors: Toner and Darlow
Venue: International Conference on Machine Learning, 2024
DOI: none
Preprint: arXiv:2403.14587v2
Code: https://github.com/sir-lab/linear-forecasting/tree/9abf0db2b73ff27ebdaf8b852d9eca0fed660b71
ID: 439
Family: Model > Linear > Regression
Tasks: Forecasting
Published: https://proceedings.mlr.press/v235/toner24a.html
OpenReview: https://openreview.net/forum?id=xl82CcbYaT

Each forecast step is a linear function of the raw look-back window plus a free intercept, solved in closed form.
This is the plain "OLS" row of Toner and Darlow (ICML 2024, PMLR v235; arXiv:2403.14587v2), Table 2.
Their instance-normalized variant, OLS+IN, is the separate `OLSIN` model.

The official script fits Ridge 1e-5 for stability (`ridge`) and pools channels except on Weather (`individual`).
It keeps 1,000,000 rows on Electricity and Traffic (`max_train_samples`, the official `max_train_N`).
The solver and its options are `layers/LeastSquares.py`.
"""

from dataclasses import dataclass

from kairots.layers.LeastSquares import LeastSquares


class OLS(LeastSquares):
    GROUP = "Linear > Regression"
    TASKS = ("Forecasting",)
    STRATEGIES = ("LocalOnly", "Centralized")
    REQUIRES = {"learner.name": ("Estimator",)}

    @dataclass(kw_only=True)
    class Config(LeastSquares.Config):
        name: str = "OLS"
