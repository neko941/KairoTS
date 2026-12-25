import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from kairots.data import sources
from kairots.data.sources._har import CHANNELS
from kairots.data.sources.HAR70Plus import HAR70Plus
from kairots.data.sources.HARTH import HARTH
from kairots.data.sources.UCIHAR import CHANNELS as UCI_CHANNELS
from kairots.data.sources.UCIHAR import UCIHAR


def write_subject(path: Path, *, codes: list[int], scale: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    steps = len(codes)
    frame = pl.DataFrame(
        {
            "timestamp": [
                f"2021-01-01 00:00:{index:02d}.000" for index in range(steps)
            ],
            **{
                channel: np.arange(steps, dtype=float) * scale + offset
                for offset, channel in enumerate(CHANNELS)
            },
            "label": codes,
        }
    )
    frame.write_csv(path)


def test_har70plus_download_declaration_and_load(tmp_path: Path) -> None:
    config = HAR70Plus.Config(
        raw_path=str(tmp_path),
        subjects=("501", "502"),
        test_subjects=("502",),
        window_seconds=0.1,
    )
    assert config.input_length == 5
    assert config.num_classes == 7
    (remote,) = HAR70Plus.remote_files(config=config)
    assert remote.path == "har70.zip"
    assert remote.urls == ("https://archive.ics.uci.edu/static/public/780/har70.zip",)
    assert remote.sha256 == (
        "5db89b85c1a4f494f51fcc6661eb2ad41dd7efbc4799c776e794c56fb439e5c3"
    )
    assert remote.extract == "archive"
    paths = HAR70Plus.raw_files(config=config)
    assert [path.relative_to(tmp_path).as_posix() for path in paths] == [
        "archive/har70plus/501.csv",
        "archive/har70plus/502.csv",
    ]
    # 12 steps: two pure windows (1s, then 6s crossing into 7s is dropped
    # at the second start only if mixed); starts 0, 5, 10 -> windows at
    # 0 (all 1) and 5 (all 6) are pure, 10 is too short.
    write_subject(paths[0], codes=[1] * 5 + [6] * 7)
    write_subject(paths[1], codes=[8] * 10)
    data = HAR70Plus.load(config=config)
    assert [name for name, _ in data.clients] == ["501", "502"]
    first, second = (frame for _, frame in data.clients)
    assert first.height == 10
    assert first.get_column("label").unique().sort().to_list() == [0, 4]
    assert set(first.get_column("fold")) == {"train"}
    assert second.height == 10
    assert set(second.get_column("fold")) == {"test"}
    assert second.get_column("label").unique().to_list() == [6]
    assert data.manifest_fields["classes"][0] == "walking"
    assert data.manifest_fields["label_codes"] == [1, 3, 4, 5, 6, 7, 8]
    assert data.manifest_fields["windows_per_subject"] == {"501": 2, "502": 2}


def test_harth_download_declaration_downsample_and_labels(tmp_path: Path) -> None:
    config = HARTH.Config(
        raw_path=str(tmp_path), subjects=("S006",), window_seconds=0.1
    )
    assert config.num_classes == 12
    (remote,) = HARTH.remote_files(config=config)
    assert remote.urls == ("https://archive.ics.uci.edu/static/public/779/harth.zip",)
    assert remote.sha256 == (
        "2ab54d6b11467ddbe998dfb60355f9f1ae181b0af7a89e7c78bb7af2cf16b64a"
    )
    (path,) = HARTH.raw_files(config=config)
    assert path.relative_to(tmp_path).as_posix() == "archive/harth/S006.csv"
    # S006 is stored at 100 Hz: 20 steps pair-average to 10 at 50 Hz,
    # giving two pure 5-step windows of cycling (sit, inactive).
    write_subject(path, codes=[130] * 20)
    data = HARTH.load(config=config)
    (name, frame) = data.clients[0]
    assert name == "S006"
    assert frame.height == 10
    assert frame.get_column("label").unique().to_list() == [10]
    # Pair-averaged back_x: mean(0, 1), mean(2, 3), ...
    assert frame.get_column("back_x").to_list() == [
        0.5,
        2.5,
        4.5,
        6.5,
        8.5,
        10.5,
        12.5,
        14.5,
        16.5,
        18.5,
    ]
    assert data.manifest_fields["rows_per_subject"] == {"S006": 10}


def test_har_unknown_subject_and_code_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown HAR70Plus subjects"):
        HAR70Plus.Config(subjects=("999",))
    config = HAR70Plus.Config(
        raw_path=str(tmp_path), subjects=("501",), window_seconds=0.1
    )
    (path,) = HAR70Plus.raw_files(config=config)
    write_subject(path, codes=[2] * 10)
    with pytest.raises(ValueError, match="unknown activity codes"):
        HAR70Plus.load(config=config)


def write_uci_inner(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for fold, subjects, codes in (
            ("train", [1, 1, 2], [1, 4, 6]),
            ("test", [3, 3], [2, 5]),
        ):
            root = f"UCI HAR Dataset/{fold}"
            bundle.writestr(
                f"{root}/subject_{fold}.txt", "\n".join(map(str, subjects)) + "\n"
            )
            bundle.writestr(f"{root}/y_{fold}.txt", "\n".join(map(str, codes)) + "\n")
            for offset, channel in enumerate(UCI_CHANNELS):
                rows = [
                    " ".join(str(offset + step / 100) for step in range(128))
                    for _ in subjects
                ]
                bundle.writestr(
                    f"{root}/Inertial Signals/{channel}_{fold}.txt",
                    "\n".join(rows) + "\n",
                )
    content = buffer.getvalue()
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def test_ucihar_download_declaration_and_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = UCIHAR.Config(raw_path=str(tmp_path))
    assert config.input_length == 128
    assert config.num_classes == 6
    assert len(config.input_channels) == 9
    (remote,) = UCIHAR.remote_files(config=config)
    assert remote.urls == (
        "https://archive.ics.uci.edu/static/public/240/"
        "human+activity+recognition+using+smartphones.zip",
    )
    assert remote.sha256 == (
        "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
    )
    assert remote.extract == "archive"
    (path,) = UCIHAR.raw_files(config=config)
    assert path.relative_to(tmp_path).as_posix() == "archive/UCI HAR Dataset.zip"
    digest = write_uci_inner(path)
    # The package name turns into the class once the registry has loaded it.
    monkeypatch.setattr(sys.modules[UCIHAR.__module__], "INNER_SHA256", digest)
    data = UCIHAR.load(config=config)
    assert [name for name, _ in data.clients] == ["1", "2", "3"]
    heights = {name: frame.height for name, frame in data.clients}
    assert heights == {"1": 256, "2": 128, "3": 256}
    folds = {name: set(frame.get_column("fold")) for name, frame in data.clients}
    assert folds == {"1": {"train"}, "2": {"train"}, "3": {"test"}}
    labels = {
        name: frame.get_column("label").unique().sort().to_list()
        for name, frame in data.clients
    }
    assert labels == {"1": [0, 3], "2": [5], "3": [1, 4]}
    assert data.manifest_fields["windows_per_fold"] == {"train": 3, "test": 2}
    assert data.manifest_fields["train_subjects"] == [1, 2]
    assert data.manifest_fields["test_subjects"] == [3]


def test_har_sources_registered() -> None:
    assert {"HAR70Plus", "HARTH", "UCIHAR"} <= set(sources.names())
    assert sources.get(name="HAR70Plus") is HAR70Plus
    assert sources.get(name="HARTH") is HARTH
    assert sources.get(name="UCIHAR") is UCIHAR
