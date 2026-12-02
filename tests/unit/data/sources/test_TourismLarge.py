from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest


def test_tourism_large_reads_the_summing_matrix_and_checks_sums(
    workspace_tmp_path: Path,
) -> None:
    from kairots.data.sources.TourismLarge import TourismLarge

    root = workspace_tmp_path / "hierarchical" / "TourismLarge"
    root.mkdir(parents=True)
    pl.DataFrame(
        {
            "": ["1998-01-01", "1998-02-01"],
            "TotalAll": [3.0, 7.0],
            "AAAHol": [1.0, 3.0],
            "AAAVis": [2.0, 4.0],
        }
    ).write_csv(root / "data.csv")
    pl.DataFrame(
        {
            "": ["TotalAll", "AAAHol", "AAAVis"],
            "AAAHol": [1, 1, 0],
            "AAAVis": [1, 0, 1],
        }
    ).write_csv(root / "agg_mat.csv")
    config = TourismLarge.Config(
        raw_path=str(workspace_tmp_path), input_channels=("TotalAll", "AAAHol")
    )
    source = TourismLarge.load(config=config)
    ((_, frame),) = source.clients
    assert frame.columns == ["date", "TotalAll", "AAAHol"]
    assert frame["date"].dt.month().to_list() == [1, 2]
    assert source.manifest_fields["bottom"] == ["AAAHol"]
    assert source.manifest_fields["summing"] == {
        "TotalAll": ["AAAHol", "AAAVis"],
        "AAAHol": ["AAAHol"],
    }
    pl.DataFrame(
        {"": ["1998-01-01"], "TotalAll": [4.0], "AAAHol": [1.0], "AAAVis": [2.0]}
    ).write_csv(root / "data.csv")
    with pytest.raises(ValueError, match="sums of their bottom members"):
        TourismLarge.load(config=config)
