"""Leakage check: training must not depend on the test set.

Usage: python scripts/leakage.py Each check trains twice, once with every test value (or test sample) replaced.
It requires every train/validation number and trained parameter to match bitwise.
The test scores must change.
It covers series forecasting (FedAvg, Ditto, Prequential, TAFAS).
It covers classification (Frozen, TENT).
It also covers M4's official test fold on synthetic data (tests/integration/test_leakage.py).
It checks that TAFAS predictions and updates never read an unobserved target.
It checks that the default anomaly threshold is computed without test values.
It checks that horizon values never expose forecast targets or past-observed covariates to a model."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def main() -> int:
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/integration/test_leakage.py",
            "tests/integration/evaluation/test_TAFAS.py::test_unobserved_targets_never_reach_an_earlier_prediction",
            "tests/integration/test_continual.py::test_future_round_values_do_not_change_earlier_training",
            "tests/integration/test_groups.py::test_group_holdouts_never_train",
            "tests/integration/tasks/test_AnomalyDetection.py::test_default_threshold_uses_no_test_data",
            "tests/unit/test_covariates.py::test_future_values_of_targets_and_past_covariates_never_reach_the_model",
            "tests/unit/test_covariates.py::test_tide_reads_no_unavailable_value",
        ],
        cwd=ROOT,
    )


if __name__ == "__main__":
    raise SystemExit(main())
