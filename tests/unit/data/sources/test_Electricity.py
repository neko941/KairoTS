from __future__ import annotations

from pathlib import Path


def test_electricity_reads_tslib_columns(workspace_tmp_path: Path) -> None:
    from kairots.data.sources.Electricity import Electricity

    channels = Electricity.Config().input_channels
    assert len(channels) == 321 and channels[-1] == "OT"
    raw = workspace_tmp_path / "Electricity"
    raw.mkdir()
    lines = [",".join(["date", *channels])]
    lines += [
        ",".join([f"2016-07-01 0{hour}:00:00", *["1.0"] * len(channels)])
        for hour in (2, 3)
    ]
    (raw / "electricity.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ((name, frame),) = Electricity.load(
        config=Electricity.Config(raw_path=str(raw))
    ).clients
    assert name == "electricity" and frame.columns == ["date", *channels]
    assert frame.height == 2
