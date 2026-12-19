import math
from pathlib import Path

import pytest

from kairots.data.sources import _tsf


def write_tsf(
    path: Path,
    *,
    series: list[str],
    attributes: tuple[str, ...] = ("series_name", "start_timestamp"),
    header: tuple[str, ...] = ("@frequency monthly", "@horizon 2"),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Monash archive layout",
        "@relation Tiny",
        *(
            f"@attribute {name} {'date' if name == 'start_timestamp' else 'string'}"
            for name in attributes
        ),
        *header,
        "@missing true",
        "@equallength false",
        "@data",
        *series,
    ]
    path.write_text("\n".join(lines) + "\n", encoding="cp1252")
    return path


def test_tsf_reads_attributes_header_and_missing_values(tmp_path: Path) -> None:
    path = write_tsf(
        tmp_path / "tiny.tsf",
        series=[
            "T1:1974-01-01 00-00-00:1,2,?,4",
            "T2:1975-01-01 00-00-00:5,6,7",
        ],
    )
    tsf = _tsf.read(path=path)
    assert tsf.attributes == ["series_name", "start_timestamp"]
    assert tsf.header["horizon"] == "2"
    assert tsf.rows[1] == {
        "series_name": "T2",
        "start_timestamp": "1975-01-01 00-00-00",
    }
    assert math.isnan(tsf.series[0][2])
    clients = _tsf.clients(tsf=tsf, test_steps=[2, 1], name="Tiny")
    assert [name for name, _ in clients] == ["T1", "T2"]
    assert clients[0][1].get_column("fold").to_list() == [
        "train",
        "train",
        "test",
        "test",
    ]
    assert clients[1][1].get_column("fold").to_list() == ["train", "train", "test"]


def test_tsf_rejects_bad_lines_and_short_series(tmp_path: Path) -> None:
    path = write_tsf(tmp_path / "bad.tsf", series=["T1:1,2,3"])
    with pytest.raises(ValueError, match="expected 3"):
        _tsf.read(path=path)
    path = write_tsf(tmp_path / "short.tsf", series=["T1:1974-01-01 00-00-00:1,2"])
    tsf = _tsf.read(path=path)
    with pytest.raises(ValueError, match="2 test steps for 2 values"):
        _tsf.clients(tsf=tsf, test_steps=[2], name="Tiny")
    path = write_tsf(
        tmp_path / "dup.tsf",
        series=["T1:1974-01-01 00-00-00:1,2,3", "T1:1974-01-01 00-00-00:1,2,3"],
    )
    with pytest.raises(ValueError, match="duplicate"):
        _tsf.clients(tsf=_tsf.read(path=path), test_steps=[1, 1], name="Tiny")


def test_tsf_zenodo_address() -> None:
    assert _tsf.zenodo(record="4656193", stem="m1_yearly_dataset") == (
        "https://zenodo.org/api/records/4656193/files/m1_yearly_dataset.zip/content"
    )
