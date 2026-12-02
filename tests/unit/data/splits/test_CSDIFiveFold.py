from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl


def test_csdi_physionet_hourly_source_and_patient_folds(
    workspace_tmp_path: Path,
) -> None:
    import io
    import tarfile

    from kairots.data.sources.PhysioNet2012 import CSDI_VARIABLES, PhysioNet2012
    from kairots.data.splits.CSDIFiveFold import CSDIFiveFold

    archive = workspace_tmp_path / "set-a.tar.gz"
    text = (
        "Time,Parameter,Value\n00:10,HR,80\n00:50,HR,90\n01:05,HR,100\n01:40,Temp,37\n"
    )
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("set-a/1.txt")
        member.size = len(text.encode())
        tar.addfile(member, io.BytesIO(text.encode()))
        empty = "Time,Parameter,Value\n00:00,RecordID,2\n"
        member = tarfile.TarInfo("set-a/2.txt")
        member.size = len(empty.encode())
        tar.addfile(member, io.BytesIO(empty.encode()))
    loaded = PhysioNet2012.load(
        config=PhysioNet2012.Config(
            raw_path=str(workspace_tmp_path),
            protocol="csdi",
            input_length=48,
            input_channels=CSDI_VARIABLES,
            normalization="train_only",
        )
    )
    frame = loaded.clients[0][1]
    assert frame.height == 96
    assert frame.get_column("HR").head(2).to_list() == [90.0, 100.0]
    assert frame.get_column("Temp").head(2).to_list() == [None, 37.0]
    assert len(loaded.input_channels) == 35
    assert frame.filter(pl.col("sample") == 1).select("HR").null_count().item() == 48
    historical = PhysioNet2012.load(
        config=PhysioNet2012.Config(
            raw_path=str(workspace_tmp_path),
            protocol="csdi",
            input_length=48,
            input_channels=CSDI_VARIABLES,
        )
    ).clients[0][1]
    assert historical.get_column("HR").head(2).to_list() == [-1.0, 1.0]

    samples = pl.DataFrame(
        {"sample": range(10), "fold": ["train"] * 10, "label": [0] * 10}
    )
    policy = CSDIFiveFold(config=CSDIFiveFold.Config(fold=2))
    splits = policy.split(samples=samples)
    assert len(splits["test"]) == 2
    assert len(splits["validation"]) == 1
    assert len(splits["train"]) == 7
    assert not set(splits["train"]) & set(splits["validation"])
    assert not set(splits["train"]) & set(splits["test"])
    indices = np.arange(10)
    np.random.RandomState(1).shuffle(indices)
    test = indices[4:6]
    remaining = np.delete(indices, np.arange(4, 6))
    np.random.RandomState(1).shuffle(remaining)
    assert splits["test"] == test.tolist()
    assert splits["train"] == remaining[:7].tolist()
    assert splits["validation"] == remaining[7:].tolist()
