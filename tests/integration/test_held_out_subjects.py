"""Whole subjects held out with a HAR source's `test_subjects` run end to end."""

import json
from pathlib import Path

import numpy as np
import pytest

from kairots.config.schema import Experiment
from kairots.data.sources.HAR70Plus import HAR70Plus
from kairots.runtime.orchestrator import run
from tests.unit.data.sources.test_HAR import write_subject

SUBJECTS = ("501", "502", "503", "504")


def _experiment(*, root: Path, split: dict[str, object]) -> Experiment:
    config = HAR70Plus.Config(
        raw_path=str(root / "raw"), subjects=SUBJECTS, window_seconds=0.1
    )
    generator = np.random.default_rng(0)
    codes = [code for code in (1, 3, 6, 7, 8) for _ in range(60)]
    for path in HAR70Plus.raw_files(config=config):
        write_subject(path, codes=codes, scale=generator.uniform(0.5, 1.5))
    return Experiment.from_dict(
        values={
            "task": {"name": "Classification"},
            "data": {
                "source": {
                    "name": "HAR70Plus",
                    "raw_path": str(root / "raw"),
                    "download": False,
                    "batch_size": 32,
                    "window_seconds": 0.1,
                    "num_classes": 7,
                    "subjects": list(SUBJECTS),
                    "test_subjects": ["503", "504"],
                },
                "partition": {"name": "PerFile"},
                "split": split,
                "scaler": {"name": "Standard"},
                "view": {"name": "Offline"},
                "store": {"name": "Parquet", "root": str(root / "datasets")},
            },
            "model": {"name": "DLinear"},
            "learner": {"name": "Gradient", "learning_rate": 0.001},
            "strategy": {"name": "FedAvg", "iterations": 1},
            "evaluation": {"name": "Frozen"},
            "runtime": {
                "name": "Serial",
                "device": "cpu",
                "runs_dir": str(root / "runs"),
                "save_checkpoints": False,
            },
        }
    )


@pytest.mark.parametrize(
    ("split", "seen_test"),
    [
        ({"name": "Predefined", "seed": 0, "min_windows": 1}, False),
        ({"name": "ClassTimeRatio", "test_ratio": 0.2, "min_windows": 1}, True),
    ],
)
def test_held_out_subjects_are_unseen_clients_scored_on_test(
    tmp_path: Path, split: dict[str, object], seen_test: bool
) -> None:
    # Before the fix, the Predefined split left the training subjects without test
    # windows and the held-out ones without train windows, so every client fell
    # below min_windows and the run stopped with no clients.
    result = run(experiment=_experiment(root=tmp_path, split=split))
    manifest = json.loads((Path(result.run_dir) / "manifest.json").read_text())
    held_out = {
        entry["client_id"]: entry["window_counts"]
        for entry in manifest["clients"]
        if entry.get("held_out")
    }
    assert sorted(held_out) == manifest["unseen_clients"] == [2, 3]
    assert all(counts["train"] == 0 < counts["test"] for counts in held_out.values())
    assert not manifest["exclusions"]
    metrics = result.rounds[-1]
    assert "unseen_generalization_test_pooled_accuracy" in metrics
    assert ("generalization_test_pooled_accuracy" in metrics) is seen_test
