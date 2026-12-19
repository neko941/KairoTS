"""UCI-HAR (Anguita et al., ESANN 2013; UCI 240): smartphone activity recognition.

Granularity: 50 Hz
Variates: 9
Clients: 30 subjects
Samples: 10,299 windows of 128 steps
Download: Auto

30 volunteers wore a waist-mounted smartphone while performing six activities: walking, walking upstairs, walking downstairs, sitting, standing, laying.
Their codes are 1-6, and labels are indices into that ordered class list.
The archive's pre-windowed inertial signals are used: body acceleration, gyroscope and total acceleration, three axes each.
A window is 128 steps (2.56 s), and windows overlap by 50%.
The official subject-disjoint split is kept: 21 subjects train (7,352 windows) and 9 test (2,947 windows).
Each subject is one client, with its fold on every sample, in the archive's row order.
`ClassTimeRatio` with `ignore_folds` instead cuts every subject's activities 80/20 by that order.
The UCI archive holds a second zip with the dataset; its digest is pinned, and members are read in memory, never extracted.
"""

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.Panel import Panel

URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
OUTER_SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
INNER_NAME = "UCI HAR Dataset.zip"
INNER_SHA256 = "2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0"
CHANNELS = (
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
)
CLASSES = {
    1: "walking",
    2: "walking_upstairs",
    3: "walking_downstairs",
    4: "sitting",
    5: "standing",
    6: "laying",
}
FOLDS = ("train", "test")
INPUT_LENGTH = 128


@dataclass(kw_only=True)
class UCIHAR(Panel):
    GROUP = "Health"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "UCIHAR"
        raw_path: str = "datasets/UCIHAR/raw"
        input_channels: tuple[str, ...] = CHANNELS
        input_length: int = INPUT_LENGTH
        num_classes: int = len(CLASSES)

        def __post_init__(self) -> None:
            if self.input_channels != CHANNELS:
                raise ValueError("UCIHAR input_channels are the nine inertial axes")
            if self.input_length != INPUT_LENGTH:
                raise ValueError("UCIHAR input_length is fixed by the archive")
            if self.num_classes != len(CLASSES):
                raise ValueError("UCIHAR num_classes is fixed by the archive")

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [Path(config.raw_path) / "archive" / INNER_NAME]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return (
            RemoteFile(
                path="human+activity+recognition+using+smartphones.zip",
                urls=(URL,),
                sha256=OUTER_SHA256,
                extract="archive",
            ),
        )

    @classmethod
    def load(cls, *, config: Config) -> UCIHAR:
        (path,) = cls.raw_files(config=config)
        if not path.is_file():
            raise FileNotFoundError(f"UCIHAR raw file does not exist: {path}")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != INNER_SHA256:
            raise ValueError(f"{path.name} does not match its pinned sha256")
        per_subject: dict[int, list[tuple[str, int, np.ndarray]]] = {}
        fold_subjects: dict[str, list[int]] = {}
        fold_windows: dict[str, int] = {}
        with zipfile.ZipFile(io.BytesIO(content)) as bundle:
            for fold in FOLDS:
                root = f"UCI HAR Dataset/{fold}"
                subjects = np.loadtxt(
                    io.BytesIO(bundle.read(f"{root}/subject_{fold}.txt")), dtype=int
                )
                codes = np.loadtxt(
                    io.BytesIO(bundle.read(f"{root}/y_{fold}.txt")), dtype=int
                )
                signals = np.stack(
                    [
                        np.loadtxt(
                            io.BytesIO(
                                bundle.read(
                                    f"{root}/Inertial Signals/{channel}_{fold}.txt"
                                )
                            )
                        )
                        for channel in CHANNELS
                    ],
                    axis=2,
                )
                if signals.shape != (len(subjects), INPUT_LENGTH, len(CHANNELS)):
                    raise ValueError(
                        f"{fold}: signals {signals.shape}, expected "
                        f"({len(subjects)}, {INPUT_LENGTH}, {len(CHANNELS)})"
                    )
                if len(codes) != len(subjects):
                    raise ValueError(f"{fold}: labels and subjects differ in length")
                unknown = sorted(set(codes.tolist()) - set(CLASSES))
                if unknown:
                    raise ValueError(f"{fold}: unknown activity codes {unknown}")
                fold_subjects[fold] = sorted(set(subjects.tolist()))
                fold_windows[fold] = len(subjects)
                for subject, code, window in zip(subjects, codes, signals, strict=True):
                    per_subject.setdefault(int(subject), []).append(
                        (fold, int(code) - 1, window)
                    )
        clients: list[tuple[str, pl.DataFrame]] = []
        sample_id = 0
        for subject in sorted(per_subject):
            entries = per_subject[subject]
            count = len(entries)
            stacked = np.stack([entry[2] for entry in entries])
            clients.append(
                (
                    str(subject),
                    pl.DataFrame(
                        {
                            "sample": np.repeat(
                                np.arange(sample_id, sample_id + count, dtype=np.int32),
                                INPUT_LENGTH,
                            ),
                            "step": np.tile(
                                np.arange(INPUT_LENGTH, dtype=np.int32), count
                            ),
                            "fold": np.repeat(
                                [entry[0] for entry in entries], INPUT_LENGTH
                            ),
                            "label": np.repeat(
                                np.array(
                                    [entry[1] for entry in entries], dtype=np.int32
                                ),
                                INPUT_LENGTH,
                            ),
                            **dict(
                                zip(
                                    CHANNELS,
                                    stacked.reshape(-1, len(CHANNELS)).T,
                                    strict=True,
                                )
                            ),
                        }
                    ),
                )
            )
            sample_id += count
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "raw_files": [str(path)],
                "classes": list(CLASSES.values()),
                "label_codes": list(CLASSES),
                "subjects": [str(subject) for subject in sorted(per_subject)],
                "train_subjects": fold_subjects["train"],
                "test_subjects": fold_subjects["test"],
                "windows_per_fold": fold_windows,
                "sampling_hz": 50,
            },
        )
