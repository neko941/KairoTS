"""Anomaly scores ranked without a threshold.

The scores are those of `Calibrated`, but no threshold is set and no calibration phase is read.
The metrics compare the raw test scores with the labels: AUROC, AUPRC, VUSROC, VUSPR and PATE.
`washout` drops the first test steps of every client from the metrics, while a recurrent model still settles.
The mean over clients (`mean_client_*`) is the average over test series that papers report."""

from dataclasses import dataclass, field
from typing import Annotated, Any

from torch import Tensor

from kairots.evaluation._anomaly import AnomalyScoring
from kairots.limits import Range, check


@dataclass(kw_only=True)
class Ranked(AnomalyScoring):
    GROUP = "Anomaly ranking"
    GIVES = ("anomaly_scores", "scores")
    # The defaults below replace the task's metrics, which need a threshold.
    OWN_METRICS = True

    @dataclass(kw_only=True)
    class Config(AnomalyScoring.Config):
        name: str = "Ranked"
        metrics: dict[str, tuple[str, ...]] = field(
            default_factory=lambda: {
                "validation": (),
                "test": ("AUROC", "AUPRC", "VUSPR", "PATE"),
            }
        )
        # First test steps of each client left out of the metrics.
        washout: Annotated[int, Range(low=0)] = 0

        def __post_init__(self) -> None:
            check(self)

    config: Config

    def __init__(self, *, config: Config, loss_function: Any) -> None:
        super().__init__(config=config, loss_function=loss_function)

    def _predictions(
        self,
        *,
        phase: str,
        scores: Tensor,
        labels: Tensor,
        splits: dict[str, list[tuple[int, int]]],
        score: Any,
    ) -> tuple[Tensor, Tensor]:
        washout = self.config.washout
        if washout >= len(scores):
            raise ValueError(f"washout={washout} leaves no step to score")
        return scores[washout:], labels[washout:]
