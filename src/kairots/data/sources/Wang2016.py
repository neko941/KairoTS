"""SSVEP benchmark (Wang et al. 2016): 40 flickering targets, one client per subject.

Title: A Benchmark Dataset for SSVEP-Based Brain–Computer Interfaces
Authors: Wang et al.
Venue: IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2017
DOI: 10.1109/TNSRE.2016.2627556
Preprint: none
Code: none
ID: 104025967
Family: Data > Source
Tasks: Classification
Granularity: 250 Hz
Variates: 64
Clients: 35 subjects
Samples: 240 trials per subject
Download: Auto
Licence: CC BY 4.0

Thirty-five healthy subjects fixated one of 40 characters flickering at 8 to 15.8 Hz in 0.2 Hz steps, six blocks of 40 trials.
Epochs are pre-cut by the release: 6 seconds at 250 Hz, 0.5 seconds before stimulus onset and 5.5 seconds after.
Windows start at `offset_seconds` and run for `window_seconds`; the default is the 5-second stimulation period, a gray area.
Class labels are target indices; the per-target frequency and phase table is not part of this mirror, so no frequency is claimed per class.
The release defines no split, so subject-held-out folds are a gray area.
Only the selected subjects download, about 106 MB each, checked against the mirror MD5 sums.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kairots.data._download import RemoteFile
from kairots.data.kinds.Panel import Panel
from kairots.data.sources._mat import load_mat
from kairots.data.sources._panel import panel_client

URL_ROOT = "https://zenodo.org/api/records/14865172/files"
SAMPLING_HZ = 250
EPOCH_STEPS = 1500
SUBJECTS = tuple(f"S{number}" for number in range(1, 36))
MD5 = {
    "S1": "281fc8e77da9f1957823624c85b40feb",
    "S2": "004c1e52b0b2c5607f5b6b347dc8fc2d",
    "S3": "fb752ad0ad957c3544b4584bc293cfee",
    "S4": "6dd06df6ffb00d3dcc563c8602d87c3b",
    "S5": "dd9016d2844698010dec5f5061c5c81a",
    "S6": "5c1e3401097deba330a2eccedb4a883d",
    "S7": "fe63a5523576f76e5b5b3e7108cad720",
    "S8": "c3b945bf6ac866f3b9546fd1138ee268",
    "S9": "7957d827bbb28f1eb6b918fa0236dc61",
    "S10": "c61d6d7d99b783618ed8dd2fd54f52d3",
    "S11": "9d968c6e04b6f82c6e3fbe99235ceefc",
    "S12": "036678899589c341658ba75bfd845bff",
    "S13": "b35627676664ae92a0ff7803941fc70b",
    "S14": "e8733da6dae847d94224bb4ac0fd6484",
    "S15": "12bcc1dd51a65806e53a08925bbfa715",
    "S16": "72d5cfe8c2e1f322aa873fdfa662d4f9",
    "S17": "a872db3268978dc465e6396ea7805abc",
    "S18": "421ce3e424fb0d152679fbc3c2019e51",
    "S19": "63c7f37b58c5830455107f1374ccccd5",
    "S20": "7c50f866da76b184cf8c3a8dd8749b91",
    "S21": "06d7657e4371650b19ff231a566f9c05",
    "S22": "e9e530f82842636963982c028c8cdea3",
    "S23": "cd5d107d9b17004e0d987781f502641a",
    "S24": "8d1a27bb45baecba380dddded435dfc6",
    "S25": "3b3f8b02ca96fe96033e016583209dd0",
    "S26": "958a806714a11cc74c7a4827f7256fe7",
    "S27": "54948d6d2166706f883a86dd523306fb",
    "S28": "909c2e5945b6f367a91a098f15874742",
    "S29": "8a7c994120f1b1ee9cf14f84957ac2bc",
    "S30": "02b71137aef753cf0a74cbc7637ba7fe",
    "S31": "ea14e036a6d6267cbb019c25a0f1c16e",
    "S32": "416b434283bd4ae5bc8581e17503551e",
    "S33": "24aa136669e9e032a15547c699d82c35",
    "S34": "f622bc4fea31f7b90df6d6ec8b9a8c62",
    "S35": "c80b7c72abad0e17ab8eab27d549e316",
}
CHANNELS = (
    "FP1",
    "FPZ",
    "FP2",
    "AF3",
    "AF4",
    "F7",
    "F5",
    "F3",
    "F1",
    "FZ",
    "F2",
    "F4",
    "F6",
    "F8",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "T7",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "T8",
    "M1",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPZ",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "M2",
    "P7",
    "P5",
    "P3",
    "P1",
    "PZ",
    "P2",
    "P4",
    "P6",
    "P8",
    "PO7",
    "PO5",
    "PO3",
    "POz",
    "PO4",
    "PO6",
    "PO8",
    "CB1",
    "O1",
    "Oz",
    "O2",
    "CB2",
)
CLASSES = [f"target{index:02d}" for index in range(40)]


@dataclass(kw_only=True)
class Wang2016(Panel):
    GROUP = "Health"
    EXTRA = "signal"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "Wang2016"
        raw_path: str = "datasets/Wang2016/raw"
        input_channels: tuple[str, ...] = CHANNELS
        # Empty reads all 35 subjects.
        subjects: tuple[str, ...] = ()
        test_subjects: tuple[str, ...] = ()
        validation_subjects: tuple[str, ...] = ()
        offset_seconds: float = 0.5
        window_seconds: float = 5.0
        input_length: int = 0
        num_classes: int = len(CLASSES)

        def __post_init__(self) -> None:
            chosen = self.subjects or SUBJECTS
            unknown = (
                set(chosen) | set(self.test_subjects) | set(self.validation_subjects)
            ) - set(SUBJECTS)
            if unknown:
                raise ValueError(f"unknown Wang2016 subjects {sorted(unknown)}")
            if set(self.test_subjects) & set(self.validation_subjects):
                raise ValueError(
                    "Wang2016 test_subjects and validation_subjects overlap"
                )
            if not set(self.test_subjects) <= set(chosen) or not set(
                self.validation_subjects
            ) <= set(chosen):
                raise ValueError(
                    "Wang2016 fold subjects must be among the loaded subjects"
                )
            if self.input_channels != CHANNELS:
                raise ValueError(
                    "Wang2016 input_channels are the 64 scalp EEG channels"
                )
            if self.offset_seconds < 0 or self.window_seconds <= 0:
                raise ValueError(
                    "Wang2016 needs offset_seconds >= 0, window_seconds > 0"
                )
            length = int(self.window_seconds * SAMPLING_HZ + 0.5)
            offset = int(self.offset_seconds * SAMPLING_HZ + 0.5)
            if offset + length > EPOCH_STEPS:
                raise ValueError("Wang2016 window runs past the 6-second epoch")
            if self.input_length and self.input_length != length:
                raise ValueError("Wang2016 input_length follows window_seconds")
            self.input_length = length
            if self.num_classes != len(CLASSES):
                raise ValueError("Wang2016 num_classes is fixed by the release")

    @classmethod
    def _subjects(cls, *, config: Config) -> tuple[str, ...]:
        chosen = config.subjects or SUBJECTS
        return tuple(subject for subject in SUBJECTS if subject in chosen)

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [
            Path(config.raw_path) / f"{subject}.mat"
            for subject in cls._subjects(config=config)
        ]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return tuple(
            RemoteFile(
                path=f"{subject}.mat",
                urls=(f"{URL_ROOT}/{subject}.mat/content",),
                md5=MD5[subject],
            )
            for subject in cls._subjects(config=config)
        )

    @classmethod
    def load(cls, *, config: Config) -> Wang2016:
        root = Path(config.raw_path)
        length = config.input_length
        offset = int(config.offset_seconds * SAMPLING_HZ + 0.5)
        clients = []
        sample_id = 0
        for subject in cls._subjects(config=config):
            data = np.asarray(load_mat(path=root / f"{subject}.mat")["data"])
            expected = (len(CHANNELS), EPOCH_STEPS, len(CLASSES), 6)
            if data.shape != expected:
                raise ValueError(
                    f"{subject}.mat: data shape {data.shape} is not {expected}"
                )
            # (channels, steps, target, block) to (trials, window, channels),
            # block-major so each block holds every target once.
            epochs = data[:, offset : offset + length, :, :].transpose(3, 2, 1, 0)
            windows = epochs.reshape(-1, length, len(CHANNELS)).astype(np.float32)
            labels = np.tile(np.arange(len(CLASSES)), 6)
            fold = (
                "test"
                if subject in config.test_subjects
                else "validation"
                if subject in config.validation_subjects
                else "train"
            )
            clients.append(
                (
                    subject,
                    panel_client(
                        channels=CHANNELS,
                        windows=windows,
                        labels=labels,
                        fold=fold,
                        first_sample=sample_id,
                    ),
                )
            )
            sample_id += len(labels)
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "raw_files": [str(path) for path in cls.raw_files(config=config)],
                "classes": CLASSES,
                "subjects": list(cls._subjects(config=config)),
                "test_subjects": list(config.test_subjects),
                "validation_subjects": list(config.validation_subjects),
                "sampling_hz": SAMPLING_HZ,
                "trials_per_subject": {
                    subject: 240 for subject in cls._subjects(config=config)
                },
            },
        )
