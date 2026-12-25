"""AHEPA resting EEG (Miltiadous et al. 2023, OpenNeuro ds004504): dementia classification, one client per subject.

Title: A Dataset of Scalp EEG Recordings of Alzheimer's Disease, Frontotemporal Dementia and Healthy Subjects from Routine EEG
Authors: Miltiadous et al.
Venue: Data, 2023
DOI: 10.3390/data8060095
Preprint: none
Code: none
ID: none
Family: Data > Source
Tasks: Classification
Granularity: 500 Hz
Variates: 19
Clients: 88 subjects
Samples: 88 recordings (36 Alzheimer's, 23 frontotemporal dementia, 29 healthy)
Download: Auto
Licence: CC0

Eyes-closed resting EEG from routine clinical recordings, about 5 to 21 minutes per subject.
The label is the subject's diagnosis from `participants.tsv`, the same for every window of a subject.
`groups` names the diagnoses to load in label order: `A` Alzheimer's disease, `F` frontotemporal dementia, `C` healthy control.
The paper scores two problems, `["C", "A"]` and `["C", "F"]`; all three classes together are the default here and are not in the paper.
`preprocessed` reads the release's band-passed, re-referenced and artifact-cleaned files, which the authors recommend; `false` reads the raw recordings.
The paper does not say which of the two its scores use.
Windows are 4 seconds with 50% overlap, as in the paper.
Cleaning removed bad periods and joined the rest, so a window that crosses such a `boundary` is dropped, which the paper does not mention.
The paper leaves one subject out at a time; `test_subjects` and `validation_subjects` hold whole subjects out, one fold per run.
It trains on band powers of each window, while this source gives the signals.
Only the selected subjects download, about 34 MB each, from the OpenNeuro S3 bucket.
The host publishes no checksum list, so none is pinned; the S3 prefix is unversioned, snapshot 1.0.9 at port time.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kairots.data._download import RemoteFile
from kairots.data.kinds.Panel import Panel
from kairots.data.sources._mat import load_mat
from kairots.data.sources._panel import panel_client

URL_ROOT = "https://s3.amazonaws.com/openneuro.org/ds004504"
SAMPLING_HZ = 500
# participants.tsv lists the diagnoses in blocks.
GROUPS = {
    **{f"sub-{number:03d}": "A" for number in range(1, 37)},
    **{f"sub-{number:03d}": "C" for number in range(37, 66)},
    **{f"sub-{number:03d}": "F" for number in range(66, 89)},
}
CHANNELS = (
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T3",
    "T4",
    "T5",
    "T6",
    "Fz",
    "Cz",
    "Pz",
)


@dataclass(kw_only=True)
class Miltiadous2023(Panel):
    GROUP = "Health"
    TASKS = ("Classification",)
    EXTRA = "signal"

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "Miltiadous2023"
        raw_path: str = "datasets/Miltiadous2023/raw"
        input_channels: tuple[str, ...] = CHANNELS
        groups: tuple[str, ...] = ("C", "A", "F")
        # Empty reads every subject of the chosen groups.
        subjects: tuple[str, ...] = ()
        test_subjects: tuple[str, ...] = ()
        validation_subjects: tuple[str, ...] = ()
        preprocessed: bool = True
        window_seconds: float = 4.0
        # 0 steps by a whole window.
        stride_seconds: float = 2.0
        input_length: int = 0
        num_classes: int = 0

        def __post_init__(self) -> None:
            groups = tuple(self.groups)
            if len(groups) < 2 or len({*groups}) != len(groups) or {*groups} - {*"ACF"}:
                raise ValueError(
                    "Miltiadous2023 groups are two or three different ones of A, C, F"
                )
            available = {key for key, group in GROUPS.items() if group in groups}
            chosen = set(self.subjects) or available
            held_out = {*self.test_subjects, *self.validation_subjects}
            unknown = (chosen | held_out) - available
            if unknown:
                raise ValueError(
                    f"unknown Miltiadous2023 subjects {sorted(unknown)} "
                    f"for groups {list(groups)}"
                )
            if set(self.test_subjects) & set(self.validation_subjects):
                raise ValueError(
                    "Miltiadous2023 test_subjects and validation_subjects overlap"
                )
            if not held_out <= chosen:
                raise ValueError(
                    "Miltiadous2023 fold subjects must be among the loaded subjects"
                )
            if self.input_channels != CHANNELS:
                raise ValueError(
                    "Miltiadous2023 input_channels are the 19 scalp channels"
                )
            if self.window_seconds <= 0 or self.stride_seconds < 0:
                raise ValueError(
                    "Miltiadous2023 needs window_seconds > 0, stride_seconds >= 0"
                )
            length = int(self.window_seconds * SAMPLING_HZ + 0.5)
            if self.input_length not in (0, length):
                raise ValueError("Miltiadous2023 input_length follows window_seconds")
            if self.num_classes not in (0, len(groups)):
                raise ValueError("Miltiadous2023 num_classes is the number of groups")
            self.input_length = length
            self.num_classes = len(groups)

    @classmethod
    def _subjects(cls, *, config: Config) -> list[str]:
        chosen = config.subjects or GROUPS
        return [
            subject
            for subject, group in GROUPS.items()
            if subject in chosen and group in config.groups
        ]

    @classmethod
    def _records(cls, *, config: Config) -> list[str]:
        prefix = "derivatives/" if config.preprocessed else ""
        return ["participants.tsv"] + [
            f"{prefix}{subject}/eeg/{subject}_task-eyesclosed_eeg.set"
            for subject in cls._subjects(config=config)
        ]

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [Path(config.raw_path) / path for path in cls._records(config=config)]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return tuple(
            RemoteFile(path=path, urls=(f"{URL_ROOT}/{path}",))
            for path in cls._records(config=config)
        )

    @classmethod
    def _recording(cls, *, path: Path) -> tuple[np.ndarray, list[float]]:
        """`(steps, channels)` values of an EEGLAB file, and where joined pieces meet."""
        content = load_mat(path=path)
        found = tuple(str(item.labels) for item in np.atleast_1d(content["chanlocs"]))
        if found != CHANNELS or content["srate"] != SAMPLING_HZ:
            raise ValueError(
                f"{path.name}: expected {CHANNELS} at {SAMPLING_HZ} Hz, "
                f"found {found} at {content['srate']} Hz"
            )
        # EEGLAB counts samples from 1, and a cut lies half a sample before the next.
        cuts = [
            float(event.latency) - 0.5
            for event in np.atleast_1d(content["event"])
            if str(event.type) == "boundary"
        ]
        return np.asarray(content["data"], dtype=np.float32).T, cuts

    @classmethod
    def load(cls, *, config: Config) -> Miltiadous2023:
        participants, *recordings = cls.raw_files(config=config)
        with participants.open(newline="", encoding="utf-8") as handle:
            groups = {
                row["participant_id"]: row["Group"]
                for row in csv.DictReader(handle, delimiter="\t")
            }
        length = config.input_length
        stride = int(config.stride_seconds * SAMPLING_HZ + 0.5) or length
        clients = []
        windows_per_subject: dict[str, int] = {}
        sample_id = 0
        subjects = cls._subjects(config=config)
        for subject, path in zip(subjects, recordings, strict=True):
            if groups.get(subject) != GROUPS[subject]:
                raise ValueError(f"{subject}: participants.tsv has another diagnosis")
            values, cuts = cls._recording(path=path)
            begins = [
                begin
                for begin in range(0, len(values) - length + 1, stride)
                if not any(begin < cut < begin + length for cut in cuts)
            ]
            if not begins:
                raise ValueError(f"{path.name}: no window of {length} steps")
            fold = (
                "test"
                if subject in config.test_subjects
                else "validation"
                if subject in config.validation_subjects
                else "train"
            )
            label = list(config.groups).index(GROUPS[subject])
            clients.append(
                (
                    subject,
                    panel_client(
                        channels=CHANNELS,
                        windows=np.stack(
                            [values[begin : begin + length] for begin in begins]
                        ),
                        labels=np.full(len(begins), label, dtype=np.int32),
                        fold=fold,
                        first_sample=sample_id,
                    ),
                )
            )
            windows_per_subject[subject] = len(begins)
            sample_id += len(begins)
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "raw_files": [str(path) for path in cls.raw_files(config=config)],
                "classes": list(config.groups),
                "subjects": subjects,
                "test_subjects": list(config.test_subjects),
                "validation_subjects": list(config.validation_subjects),
                "sampling_hz": SAMPLING_HZ,
                "preprocessed": config.preprocessed,
                "windows_per_subject": windows_per_subject,
            },
        )
