"""Fit histogram gradient-boosted trees for multivariate forecasts.

Title: XGBoost: A Scalable Tree Boosting System
Authors: Chen and Guestrin
Venue: ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2016
DOI: 10.1145/2939672.2939785
Preprint: arXiv:1603.02754v3
Code: none
ID: 2899867
Family: Model > Tree
Tasks: Classification, Regression, Ranking

.. rubric:: What

The estimator uses squared-error boosting.
It stores trees in a uint8 state buffer, keeping checkpoints and client models self-contained.

.. rubric:: Source

Chen and Guestrin, XGBoost, KDD 2016, doi:10.1145/2939672.2939785.

.. rubric:: Config fields

`input_length`, `output_length`, and `input_channels` define the flattened window.
`num_trees`, `max_depth`, and `shrinkage` control boosting.
`seed` remains for configuration compatibility because histogram fitting is deterministic.

.. rubric:: Notes

Tree split search uses quantile histograms with at most 256 bins per feature and separate trees per output value.
"""

import json
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from kairots.layers.HistogramTrees import (
    build_tree,
    cuts_for,
    predict_model,
    predict_tree,
)
from kairots.limits import Range, check
from kairots.models.base import Model


class XGBoost(Model):
    GROUP = "Tree"
    TASKS = ("Forecasting",)
    STRATEGIES = ("LocalOnly", "Centralized")
    REQUIRES = {"learner.name": ("Estimator",)}

    @dataclass(kw_only=True)
    class Config:
        name: str = "XGBoost"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 96
        output_length: Annotated[int, Range(low=1)] = 24
        input_channels: Annotated[int, Range(low=1)] = 7
        num_trees: Annotated[int, Range(low=1)] = 50
        max_depth: Annotated[int, Range(low=1)] = 6
        shrinkage: Annotated[float, Range(low=0, low_open=True, high=1)] = 0.3
        seed: int = 0

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.input_length = config.input_length
        self.output_length = config.output_length
        self.input_channels = config.input_channels
        self.num_trees = config.num_trees
        self.max_depth = config.max_depth
        self.shrinkage = config.shrinkage
        self.seed = config.seed
        self.register_buffer("booster", torch.empty(0, dtype=torch.uint8))
        self._cached_model: dict[str, Any] | None = None

    def _load_from_state_dict(  # positional: PyTorch state loading hook.
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        key = prefix + "booster"
        if key in state_dict:
            self.booster = torch.empty_like(state_dict[key], device=self.booster.device)
        self._cached_model = None
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _model(self) -> dict[str, Any] | None:
        if self.booster.numel() == 0:
            self._cached_model = None
            return None
        if self._cached_model is None:
            self._cached_model = json.loads(self.booster.cpu().numpy().tobytes())
        return self._cached_model

    @staticmethod
    def _features(*, batch_x: Tensor) -> NDArray[np.float64]:
        return (
            batch_x.detach()
            .to(dtype=torch.float64)
            .cpu()
            .numpy()
            .reshape(batch_x.shape[0], -1)
        )

    def fit(self, *, batch_x: Tensor, batch_y: Tensor) -> float:
        """Add boosting rounds on these windows and return their training MSE."""
        if batch_x.shape[0] == 0 or batch_x.shape[0] != batch_y.shape[0]:
            raise ValueError(
                "XGBoost requires aligned, nonempty input and target batches"
            )
        if batch_x.shape[1:] != (self.input_length, self.input_channels):
            raise ValueError("XGBoost input windows do not match its configured shape")
        if batch_y.shape[1:] != (self.output_length, self.input_channels):
            raise ValueError("XGBoost targets do not match its configured shape")

        features = self._features(batch_x=batch_x)
        labels = (
            batch_y.detach()
            .to(dtype=torch.float64)
            .cpu()
            .numpy()
            .reshape(batch_y.shape[0], -1)
        )
        if not np.isfinite(labels).all():
            raise ValueError("XGBoost targets must be finite")
        model = self._model()
        if model is None:
            model = {
                "base": labels.mean(axis=0).tolist(),
                "trees": [[] for _ in range(labels.shape[1])],
            }
        if len(model["base"]) != labels.shape[1]:
            raise ValueError("XGBoost output shape changed after fitting")

        cuts = cuts_for(features=features, bins=256)
        prediction = predict_model(features=features, model=model)
        for _ in range(self.num_trees):
            for output in range(labels.shape[1]):
                gradient = prediction[:, output] - labels[:, output]
                tree = build_tree(
                    features=features,
                    gradient=gradient,
                    cuts=cuts,
                    max_depth=self.max_depth,
                    learning_rate=self.shrinkage,
                )
                model["trees"][output].append(tree)
                prediction[:, output] += predict_tree(features=features, nodes=tree)

        encoded = json.dumps(model, separators=(",", ":")).encode("utf-8")
        self.booster = torch.from_numpy(
            np.frombuffer(encoded, dtype=np.uint8).copy()
        ).to(device=self.booster.device)
        self._cached_model = model
        return float(np.mean((prediction - labels) ** 2))

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        model = self._model()
        output_shape = (batch_x.shape[0], self.output_length, self.input_channels)
        if model is None:
            return torch.zeros(output_shape, device=batch_x.device, dtype=batch_x.dtype)
        prediction = predict_model(
            features=self._features(batch_x=batch_x), model=model
        )
        return torch.as_tensor(
            prediction.reshape(output_shape), device=batch_x.device, dtype=batch_x.dtype
        )
