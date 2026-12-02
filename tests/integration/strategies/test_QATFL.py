from __future__ import annotations

from pathlib import Path

import pytest
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_qatfl_trains_with_fake_quantization_and_bills_eq_11(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = ett_experiment(
        raw_path=raw,
        runs_dir=workspace_tmp_path / "runs",
        strategy="QATFL",
        iterations=2,
    ).to_dict()
    values["strategy"]["bits"] = 4
    result = run(experiment=Experiment.from_dict(values=values))
    # Two clients, each d values at 4 bits plus d and 32 bits (Eq. 11).
    for row in result.rounds:
        values_per_client = row["downlink_bytes"] // 4 // 2
        assert row["uplink_bytes"] == 2 * -(-(values_per_client * 5 + 32) // 8)
    values["strategy"]["qat_epochs"] = values["learner"]["epochs"] + 1
    with pytest.raises(ValueError, match="qat_epochs"):
        Experiment.from_dict(values=values)


def test_qatfl_runs_lloyd_max_with_adaptive_bits(workspace_tmp_path: Path) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = ett_experiment(
        raw_path=raw,
        runs_dir=workspace_tmp_path / "runs",
        strategy="QATFL",
        iterations=2,
    ).to_dict()
    values["strategy"].update(quantizer="lloyd_max", adaptive_bits=True)
    result = run(experiment=Experiment.from_dict(values=values))
    # Each client's downlink is the model plus one byte announcing the round's bits.
    for row in result.rounds:
        assert row["downlink_bytes"] % 4 == 2
