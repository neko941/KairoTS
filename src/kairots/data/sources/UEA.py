"""UEA multivariate classification archive: shared `.ts` reader and mirrors.

Granularity: Varies
Variates: Varies (6 for BasicMotions)
Clients: 9 archives
Download: Auto

`input_channels` may name some of a problem's channels; only those are read.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.Panel import Panel

# The archive site (timeseriesclassification.com) answers 401 to scripts; aeon and
# sktime ship byte-identical copies of the small problems.
MIRRORS = (
    "https://raw.githubusercontent.com/aeon-toolkit/aeon/main/aeon/datasets/data",
    "https://raw.githubusercontent.com/sktime/sktime/main/sktime/datasets/data",
)
FOLDS = ("TRAIN", "TEST")
ZENODO_RECORDS = {
    "EthanolConcentration": 11206212,
    "Handwriting": 11206227,
    "Heartbeat": 11206229,
    "SelfRegulationSCP1": 11206265,
    "LSST": 11206243,
    "PhonemeSpectra": 11206261,
    "SelfRegulationSCP2": 11206269,
}
INSECT_EQUAL_MD5 = {
    "TRAIN": "443d1a16478bb66f0750d8f9320628fd",
    "TEST": "1b8b70fd7b4aec168b4c6f2379c99d73",
}


@dataclass(kw_only=True)
class UEA(Panel):
    GROUP = "Classification archives"
    TASKS = ("Classification",)
    VARIANTS: ClassVar[
        dict[str, tuple[str, dict[str, str], tuple[str, ...], int, int]]
    ] = {
        "BasicMotions": (
            "BasicMotions",
            {
                "TRAIN": (
                    "8dc43cc6306cb679c888c01e26f91772"
                    + "ac4441a916da43bac8b79734a538b9d6"
                ),
                "TEST": (
                    "79213102bc6fca1a398ad98ce1185dff"
                    + "0208fa3d1465e687f48288946b0ff8dc"
                ),
            },
            (
                "accelerometer_x",
                "accelerometer_y",
                "accelerometer_z",
                "gyroscope_x",
                "gyroscope_y",
                "gyroscope_z",
            ),
            100,
            4,
        ),
        "EthanolConcentration": (
            "EthanolConcentration",
            {
                "TRAIN": (
                    "3255f7f6c2e0f3f6b4dbb53fee55460b"
                    + "af60c634de54088d6f69660f0b360ba8"
                ),
                "TEST": (
                    "66a1ed323a73366b7544b3f980c1a337"
                    + "22beaaabecb87a6a060755ea08a96913"
                ),
            },
            ("reading_1", "reading_2", "reading_3"),
            1751,
            4,
        ),
        "Handwriting": (
            "Handwriting",
            {
                "TRAIN": (
                    "c187e2288bd7f0667ab7453de436feeadb5dd417c5778a6c62b71852b50736cc"
                ),
                "TEST": (
                    "156ee781ad41d58b4e5d48a907aef956f5a3756e1ab2d796c785db1a47863524"
                ),
            },
            ("channel_0", "channel_1", "channel_2"),
            152,
            26,
        ),
        "Heartbeat": (
            "Heartbeat",
            {
                "TRAIN": (
                    "4c9b4e877d94e64f70b5bb8a063c7712d41b2f09290236745c9b6db08d87513a"
                ),
                "TEST": (
                    "0891d32cf46e52d4c38c6ce3c0d00180ebd18352d4654e209972d413169a96a9"
                ),
            },
            tuple(f"channel_{index}" for index in range(61)),
            405,
            2,
        ),
        "SelfRegulationSCP1": (
            "SelfRegulationSCP1",
            {
                "TRAIN": (
                    "6bb48dac41a53b44402988fda95b9c6de161811b7bf46ba00ffc0a5d927e025f"
                ),
                "TEST": (
                    "76b76e0fe709e62a7210994c6b5d87d7a5221f02d847129be1a5fa3fe7b7aaf0"
                ),
            },
            tuple(f"channel_{index}" for index in range(6)),
            896,
            2,
        ),
        "SelfRegulationSCP2": (
            "SelfRegulationSCP2",
            {
                "TRAIN": (
                    "d0ef3a7fc63fb19d0245f87574107dd5d9f673fff21080d4d49c6f8eba7020a8"
                ),
                "TEST": (
                    "aaf7f9aef7808377d826104f0bb67c3a50d504eddfe60f6e3169190502642cde"
                ),
            },
            tuple(f"channel_{index}" for index in range(7)),
            1152,
            2,
        ),
        "LSST": (
            "LSST",
            {
                "TRAIN": (
                    "34cd6eedbf0d555d737a052b1836d024"
                    + "7a699e254dafc8d2d87522301d6cd7fd"
                ),
                "TEST": (
                    "cfbd8e01f6229dbaf0b9bbdd8bd2d263"
                    + "c24089ce40688566defac3638eeb4894"
                ),
            },
            tuple(f"channel_{index}" for index in range(6)),
            36,
            14,
        ),
        "PhonemeSpectra": (
            "PhonemeSpectra",
            {
                "TRAIN": (
                    "395e370dc1d2e6f34483b5fcf981b1aa"
                    + "9516772abfeefe5ea16c63919dffd1b7"
                ),
                "TEST": (
                    "24f1f7b85759334501bcf5a96fde497f"
                    + "aec0c456f1d247c62d850be9329ea261"
                ),
            },
            tuple(f"channel_{index}" for index in range(11)),
            217,
            39,
        ),
        "InsectWingbeat": (
            "InsectWingbeat",
            {},
            tuple(f"channel_{index}" for index in range(200)),
            20,
            10,
        ),
    }

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "UEA"
        variant: str = "BasicMotions"
        raw_path: str = "datasets/UEA/raw"
        input_channels: tuple[str, ...] = (
            "accelerometer_x",
            "accelerometer_y",
            "accelerometer_z",
            "gyroscope_x",
            "gyroscope_y",
            "gyroscope_z",
        )
        input_length: int = 100
        num_classes: int = 4

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        problem = cls._variant(config=config)[0]
        return [
            Path(config.raw_path) / problem / f"{problem}_{fold}.ts" for fold in FOLDS
        ]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        problem, hashes, _, _, _ = cls._variant(config=config)
        if problem == "InsectWingbeat":
            return tuple(
                RemoteFile(
                    path=f"{problem}/{problem}_{fold}.ts",
                    urls=(
                        "https://zenodo.org/api/records/21871184/files/"
                        f"{problem}_eq_{fold}.ts/content",
                    ),
                    md5=INSECT_EQUAL_MD5[fold],
                )
                for fold in FOLDS
            )
        if problem in ZENODO_RECORDS:
            record = ZENODO_RECORDS[problem]
            urls = tuple(
                (
                    f"https://zenodo.org/api/records/{record}/files/"
                    f"{problem}_{fold}.ts/content",
                )
                for fold in FOLDS
            )
        else:
            urls = tuple(
                tuple(f"{mirror}/{problem}/{problem}_{fold}.ts" for mirror in MIRRORS)
                for fold in FOLDS
            )
        return tuple(
            RemoteFile(
                path=f"{problem}/{problem}_{fold}.ts",
                urls=urls[index],
                sha256=hashes[fold],
            )
            for index, fold in enumerate(FOLDS)
        )

    @classmethod
    def _variant(
        cls, *, config: Config
    ) -> tuple[str, dict[str, str], tuple[str, ...], int, int]:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown UEA problem {config.variant!r}")
        return cls.VARIANTS[config.variant]

    @staticmethod
    def read_ts(*, path: Path) -> tuple[list[str], list[list[list[float]]], list[str]]:
        """Parse a `.ts` file into (classes, samples, labels), preserving each series length.

        Each data line is `dim_0 values : dim_1 values : ... : label`.
        Values are comma-separated.
        `samples[i][d]` is dimension d of sample i."""
        classes: list[str] = []
        samples: list[list[list[float]]] = []
        labels: list[str] = []
        in_data = False
        with path.open(encoding="utf-8") as source:
            for line in source:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if not in_data:
                    header = line.lower()
                    if header.startswith("@classlabel"):
                        classes = line.split()[2:]
                    elif header == "@data":
                        in_data = True
                    continue
                *dimensions, label = line.split(":")
                samples.append(
                    [[float(value) for value in part.split(",")] for part in dimensions]
                )
                labels.append(label)
        return classes, samples, labels

    @classmethod
    def load(cls, *, config: Config) -> UEA:
        problem, _, channels, input_length, num_classes = cls._variant(config=config)
        if (
            not config.input_channels
            or not set(config.input_channels) <= set(channels)
            or config.input_length != input_length
            or config.num_classes != num_classes
        ):
            raise ValueError(f"{problem} config does not match its fixed schema")
        frames: list[pl.DataFrame] = []
        classes: list[str] = []
        sample_id = 0
        for fold, path in zip(FOLDS, cls.raw_files(config=config), strict=True):
            classes, samples, labels = cls.read_ts(path=path)
            # The equal-length InsectWingbeat release spells data labels in lowercase.
            class_ids = {
                label.casefold() if problem == "InsectWingbeat" else label: index
                for index, label in enumerate(classes)
            }
            for dimensions, label in zip(samples, labels, strict=True):
                if len(dimensions) != len(channels):
                    raise ValueError(
                        f"{path.name}: {len(dimensions)} dimensions, {problem} has "
                        f"{len(channels)} channels"
                    )
                length = len(dimensions[0])
                if any(len(series) != config.input_length for series in dimensions):
                    raise ValueError(
                        f"{path.name}: sample {sample_id} does not have "
                        f"{config.input_length} values in every channel"
                    )
                frames.append(
                    pl.DataFrame(
                        {
                            "sample": [sample_id] * length,
                            "step": list(range(length)),
                            "fold": [fold.lower()] * length,
                            "label": [class_ids[label]] * length,
                            **{
                                channel: dimensions[channels.index(channel)]
                                for channel in config.input_channels
                            },
                        },
                        schema_overrides={
                            "sample": pl.Int32,
                            "step": pl.Int32,
                            "label": pl.Int32,
                        },
                    )
                )
                sample_id += 1
        if len(classes) != config.num_classes:
            raise ValueError(
                f"{problem}: {len(classes)} classes, config num_classes "
                f"{config.num_classes}"
            )
        return cls(
            name=problem,
            input_channels=config.input_channels,
            timestamps={},
            clients=[(problem, pl.concat(frames))],
            manifest_fields={
                "raw_files": [str(path) for path in cls.raw_files(config=config)],
                "classes": classes,
            },
        )
