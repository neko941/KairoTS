import numpy as np
import pytest
import torch

from kairots.registry import get


def _score(*, name: str, scores: np.ndarray, labels: np.ndarray) -> float:
    metric_type = get(category="metrics", name=name)
    metric = metric_type(config=metric_type.Config())
    metric.update(prediction=torch.tensor(scores), target=torch.tensor(labels))
    return metric.compute()


def _case() -> tuple[np.ndarray, np.ndarray]:
    steps = np.arange(600)
    labels = np.isin(steps // 20, (5, 14, 15, 22)).astype(int)
    # Rounded, so scores tie.
    return np.round(np.sin(steps * 0.7) + 1.2 * np.roll(labels, 7), 2), labels


# Values of the VUS code in Key5n/IncFed-MDRS@c9c85ee, scikit-learn and the PATE 0.1.1 package.
REFERENCE = {
    "AUROC": 0.7737740384615386,
    "AUPRC": 0.49227728052340375,
    "VUSROC": 0.9215101121257205,
    "VUSPR": 0.768301692219468,
    "PATE": 0.6777783184185766,
}


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_ranking_metrics_match_the_reference_code(name: str) -> None:
    scores, labels = _case()
    assert _score(name=name, scores=scores, labels=labels) == pytest.approx(
        REFERENCE[name], abs=1e-9
    )


@pytest.mark.parametrize("name", ["AUROC", "AUPRC", "PATE"])
def test_a_perfect_ranking_scores_one(name: str) -> None:
    _, labels = _case()
    scores = labels.astype(float)
    assert _score(name=name, scores=scores, labels=labels) == pytest.approx(1)


@pytest.mark.parametrize("name", ["AUPRC", "VUSPR", "VUSROC", "PATE"])
def test_a_series_without_anomalies_is_undefined(name: str) -> None:
    assert np.isnan(_score(name=name, scores=np.arange(9.0), labels=np.zeros(9)))


def test_series_pool_by_their_mean() -> None:
    scores, labels = _case()
    metric_type = get(category="metrics", name="VUSPR")
    pooled = metric_type(config=metric_type.Config())
    for part in (scores, -scores):
        single = metric_type(config=metric_type.Config())
        single.update(prediction=torch.tensor(part), target=torch.tensor(labels))
        pooled.merge(other=single)
    expected = [
        _score(name="VUSPR", scores=part, labels=labels) for part in (scores, -scores)
    ]
    assert pooled.compute() == pytest.approx(np.mean(expected))
