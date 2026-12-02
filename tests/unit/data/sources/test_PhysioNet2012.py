from __future__ import annotations

from pathlib import Path

import pytest


def test_physionet_2012_rows_are_observation_times_with_masks(
    workspace_tmp_path: Path,
) -> None:
    import io
    import tarfile

    from kairots.data.sources.PhysioNet2012 import PhysioNet2012

    records = {
        "a": {
            1: "Time,Parameter,Value\n00:00,RecordID,1\n00:00,Age,70\n"
            "00:00,Height,-1\n00:00,ICUType,3\n00:30,HR,80\n00:30,HR,90\n"
            "02:15,Temp,37\n",
            2: "Time,Parameter,Value\n00:00,RecordID,2\n00:00,ICUType,1\n01:00,HR,60\n",
        },
        "b": {3: "Time,Parameter,Value\n00:00,RecordID,3\n00:00,ICUType,3\n"},
    }
    for letter, files in records.items():
        with tarfile.open(workspace_tmp_path / f"set-{letter}.tar.gz", "w:gz") as tar:
            for record, text in files.items():
                member = tarfile.TarInfo(f"set-{letter}/{record}.txt")
                member.size = len(text.encode())
                tar.addfile(member, io.BytesIO(text.encode()))
        (workspace_tmp_path / f"Outcomes-{letter}.txt").write_text(
            "RecordID,In-hospital_death\n"
            + "".join(f"{record},{record % 2}\n" for record in files)
        )
    config = PhysioNet2012.Config(
        raw_path=str(workspace_tmp_path),
        input_channels=("time", "Age", "Height", "HR", "Temp"),
        input_length=3,
    )
    clients = dict(PhysioNet2012.load(config=config).clients)
    assert sorted(clients) == ["CardiacSurgery", "Coronary", "Medical", "Surgical"]
    medical = clients["Medical"]
    assert medical["sample"].to_list() == [0] * 3 + [2] * 3
    assert medical["fold"].to_list() == ["train"] * 3 + ["test"] * 3
    assert medical["label"].to_list() == [1] * 6
    assert medical["time"].to_list() == [0.0, 0.5, 2.25, None, None, None]
    assert medical["Age"].to_list() == [70.0, None, None, None, None, None]
    assert medical["Height"].null_count() == 6
    assert medical["HR"].to_list() == [None, 85.0, None, None, None, None]
    # RecordID and ICUType are not variables, so the first row is 01:00.
    assert clients["Coronary"]["time"].to_list() == [1.0, None, None]
    assert clients["Coronary"]["HR"].to_list() == [60.0, None, None]
    assert clients["Surgical"].height == 0
    with pytest.raises(ValueError, match="observation times"):
        PhysioNet2012.load(
            config=PhysioNet2012.Config(**{**vars(config), "input_length": 2})
        )
