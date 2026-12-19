from dataclasses import dataclass
from pathlib import Path

import pytest

from kairots.data.sources.M1 import M1
from unit.data.sources.test_tsf import write_tsf


@dataclass(kw_only=True)
class _TinyM1(M1):
    VARIANTS = {"Tiny": ("1", "tiny", "0" * 32, 2, 2, 1)}

    @dataclass(kw_only=True)
    class Config(M1.Config):
        variant: str = "Tiny"


def test_m1_declares_pinned_zenodo_files() -> None:
    config = M1.Config(variant="Monthly", seasonality=12)
    (remote,) = M1.remote_files(config=config)
    assert remote.urls == (
        "https://zenodo.org/api/records/4656159/files/m1_monthly_dataset.zip/content",
    )
    assert remote.md5 == "c27eadcc5a010341b43099e424504d80"
    assert remote.extract == "m1_monthly_dataset"
    assert M1.raw_files(config=config)[0].as_posix() == (
        "datasets/M1/raw/m1_monthly_dataset/m1_monthly_dataset.tsf"
    )
    assert {name: value[4:] for name, value in M1.VARIANTS.items()} == {
        "Yearly": (6, 1),
        "Quarterly": (8, 4),
        "Monthly": (18, 12),
    }


def test_m1_holds_out_the_last_horizon(tmp_path: Path) -> None:
    write_tsf(
        tmp_path / "tiny" / "tiny.tsf",
        series=[
            "T1:1974-01-01 00-00-00:1,2,3,4",
            "T2:1975-01-01 00-00-00:5,6,7",
        ],
    )
    source = _TinyM1.load(config=_TinyM1.Config(raw_path=str(tmp_path)))
    assert source.name == "M1Tiny"
    folds = [frame.get_column("fold").to_list() for _, frame in source.clients]
    assert folds == [["train", "train", "test", "test"], ["train", "test", "test"]]
    assert source.manifest_fields["start_timestamps"]["T2"] == "1975-01-01 00-00-00"


def test_m1_rejects_wrong_seasonality_and_variant(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seasonality"):
        _TinyM1.load(config=_TinyM1.Config(raw_path=str(tmp_path), seasonality=4))
    with pytest.raises(ValueError, match="unknown M1 variant"):
        M1.raw_files(config=M1.Config(variant="Weekly"))
