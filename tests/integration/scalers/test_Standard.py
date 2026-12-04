from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_whole_series_scaler_fits_every_used_row_and_default_fits_train(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    values = ett_experiment(
        raw_path=raw, runs_dir=workspace_tmp_path / "runs"
    ).to_dict()
    means = []
    for whole_series in (False, True):
        values["data"]["scaler"] = {"name": "Standard", "whole_series": whole_series}
        result = run(experiment=Experiment.from_dict(values=values))
        manifest = json.loads(
            (Path(result.run_dir) / "manifest.json").read_text(encoding="utf-8")
        )
        means.append(np.array(manifest["clients"][0]["scaler"]["mean"]))
    frame = pl.read_csv(raw / "ETTh1" / "ETTh1.csv").drop("date").to_numpy()
    # 240 rows, ratios 0.6 / 0.2 / 0.2: train rows 0-143, the last test target ends at row 240.
    np.testing.assert_allclose(means[0], frame[:144].mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(means[1], frame.mean(axis=0), atol=1e-5)
