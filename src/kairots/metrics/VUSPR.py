"""Volume under the precision-recall surface over anomaly buffer widths.

Title: Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection
Authors: Paparrizos et al.
Venue: Proceedings of the VLDB Endowment, 2022
DOI: 10.14778/3551793.3551830
Preprint: none
Code: https://github.com/Key5n/IncFed-MDRS/tree/c9c85ee208df741afc91cc986a1f7fca541e2610
ID: none
Family: Anomaly detection > Threshold-free
Tasks: Anomaly detection

The buffers, thresholds and recall are those of `VUSROC`.
Each width's area is the step sum of precision over the recall gained.
"""

from dataclasses import dataclass

import numpy as np

from kairots.metrics.VUSROC import VUSROC


class VUSPR(VUSROC):
    GROUP = "Anomaly detection > Threshold-free"
    ROLES = ("metric",)
    TASKS = ("AnomalyDetection",)
    NEEDS = ("anomaly_scores", "labels")
    DIRECTION = "max"
    PHASES = ("test",)

    @dataclass(kw_only=True)
    class Config(VUSROC.Config):
        name: str = "VUSPR"

    @staticmethod
    def integrate(
        *, recall: np.ndarray, false_alarms: np.ndarray, precision: np.ndarray
    ) -> float:
        return float(np.dot(np.diff(recall, prepend=0), precision))
