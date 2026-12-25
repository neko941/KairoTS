"""Histogram gradient-boosted regression trees shared by XGBoost and FFORMAStyle.

`cuts_for` places at most `bins` split candidates per feature at value quantiles.
`build_tree` grows one tree on per-row gradients and Hessians (1 per row by default, squared error).
A split's gain and a leaf's value use the sums over its rows, with an L2 penalty of 1 on the leaf value.
A missing feature value goes to whichever side gains more; trees are lists of node dicts, so they serialize as JSON."""

from typing import Any

import numpy as np
from numpy.typing import NDArray


def cuts_for(*, features: NDArray[np.float64], bins: int) -> list[NDArray[np.float64]]:
    cuts = []
    for column in features.T:
        values = np.unique(column[np.isfinite(column)])
        if len(values) <= bins:
            cuts.append((values[:-1] + values[1:]) / 2)
        else:
            quantiles = np.linspace(0, 1, bins + 1)[1:-1]
            candidates = np.quantile(values, quantiles)
            cuts.append(np.unique(candidates))
    return cuts


def build_tree(
    *,
    features: NDArray[np.float64],
    gradient: NDArray[np.float64],
    cuts: list[NDArray[np.float64]],
    max_depth: int,
    learning_rate: float,
    hessian: NDArray[np.float64] | None = None,
) -> list[dict[str, Any]]:
    """One regression tree on `gradient`; `hessian` defaults to 1 per row (squared error).

    A leaf's value is -sum(gradient) / (sum(hessian) + 1), times `learning_rate`."""
    nodes: list[dict[str, Any]] = []
    weights = np.ones(len(gradient)) if hessian is None else hessian

    def grow(*, rows: NDArray[np.int64], depth: int) -> int:
        index = len(nodes)
        total_gradient = float(gradient[rows].sum())
        total_hessian = float(weights[rows].sum())
        total_count = float(len(rows))
        nodes.append({"feature": -1, "value": -total_gradient / (total_hessian + 1)})
        if depth >= max_depth or len(rows) < 2:
            nodes[index]["value"] *= learning_rate
            return index

        parent_score = total_gradient**2 / (total_hessian + 1)
        best_gain = 0.0
        best: tuple[int, float, bool, NDArray[np.bool_]] | None = None
        for feature_index, feature_cuts in enumerate(cuts):
            if not len(feature_cuts):
                continue
            values = features[rows, feature_index]
            missing = ~np.isfinite(values)
            finite = ~missing
            if not finite.any():
                continue
            # A value equal to a cut goes left, as `values <= threshold` below.
            bins = np.searchsorted(feature_cuts, values[finite], side="left")
            counts = np.bincount(bins, minlength=len(feature_cuts) + 1)
            sums = np.bincount(
                bins,
                weights=gradient[rows[finite]],
                minlength=len(feature_cuts) + 1,
            )
            masses = (
                counts
                if hessian is None
                else np.bincount(
                    bins,
                    weights=weights[rows[finite]],
                    minlength=len(feature_cuts) + 1,
                )
            )
            left_count = np.cumsum(counts)[:-1].astype(np.float64)
            left_mass = np.cumsum(masses)[:-1].astype(np.float64)
            left_sum = np.cumsum(sums)[:-1]
            missing_count = float(missing.sum())
            missing_mass = float(weights[rows[missing]].sum())
            missing_sum = float(gradient[rows[missing]].sum())
            for missing_left in (True, False):
                split_count = left_count + (missing_count if missing_left else 0.0)
                split_mass = left_mass + (missing_mass if missing_left else 0.0)
                split_sum = left_sum + (missing_sum if missing_left else 0.0)
                right_count = total_count - split_count
                right_mass = total_hessian - split_mass
                valid = (split_count >= 1) & (right_count >= 1)
                gain = (
                    split_sum**2 / (split_mass + 1)
                    + (total_gradient - split_sum) ** 2 / (right_mass + 1)
                    - parent_score
                )
                gain = np.where(valid, gain, -np.inf)
                candidate = int(np.argmax(gain))
                if gain[candidate] > best_gain:
                    threshold = float(feature_cuts[candidate])
                    left = (values <= threshold) | (missing & missing_left)
                    best_gain = float(gain[candidate])
                    best = (feature_index, threshold, missing_left, left)
        if best is None:
            nodes[index]["value"] *= learning_rate
            return index

        feature_index, threshold, missing_left, left_mask = best
        left_child = grow(rows=rows[left_mask], depth=depth + 1)
        right_child = grow(rows=rows[~left_mask], depth=depth + 1)
        nodes[index] = {
            "feature": feature_index,
            "threshold": threshold,
            "missing_left": missing_left,
            "left": left_child,
            "right": right_child,
            "value": 0.0,
        }
        return index

    grow(rows=np.arange(len(features), dtype=np.int64), depth=0)
    return nodes


def predict_tree(
    *, features: NDArray[np.float64], nodes: list[dict[str, Any]]
) -> NDArray[np.float64]:
    prediction = np.empty(len(features), dtype=np.float64)
    pending = [(0, np.arange(len(features), dtype=np.int64))]
    while pending:
        node_index, rows = pending.pop()
        node = nodes[node_index]
        feature = node["feature"]
        if feature < 0:
            prediction[rows] = node["value"]
            continue
        values = features[rows, feature]
        missing = ~np.isfinite(values)
        left = (values <= node["threshold"]) | (missing & node["missing_left"])
        pending.append((node["right"], rows[~left]))
        pending.append((node["left"], rows[left]))
    return prediction


def predict_model(
    *, features: NDArray[np.float64], model: dict[str, Any]
) -> NDArray[np.float64]:
    prediction = np.broadcast_to(
        model["base"], (len(features), len(model["base"]))
    ).copy()
    for output, trees in enumerate(model["trees"]):
        for nodes in trees:
            prediction[:, output] += predict_tree(features=features, nodes=nodes)
    return prediction
