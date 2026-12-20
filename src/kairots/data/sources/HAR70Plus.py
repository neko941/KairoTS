"""HAR70+ (Logacjov & Bach, UCI 780): free-living activity of older adults.

Granularity: 50 Hz
Variates: 6
Clients: 18 subjects
Samples: 2,259,597 steps
Download: Auto

18 fit-to-frail subjects aged 70-95 wore Axivity AX3 accelerometers on the lower back and right thigh.
They were recorded for about 40 minutes of semi-structured free-living activity, annotated from video.
Activity codes: 1 walking, 3 shuffling, 4 stairs ascending, 5 stairs descending, 6 standing, 7 sitting, 8 lying.
Labels are indices into that ordered class list.
Recordings are cut into `window_seconds` windows every `stride_seconds` (default: no overlap), and windows crossing an activity boundary are dropped.
There is no official split.
`test_subjects` and `validation_subjects` hold whole subjects out, and the rest train.
Under `PerFile`, each subject in `test_subjects` is an unseen client scored on test only.
`ClassTimeRatio` instead cuts every subject's activities 80/20 by time.
"""

from dataclasses import dataclass
from pathlib import Path

from kairots.data._download import RemoteFile
from kairots.data.kinds.Panel import Panel
from kairots.data.sources._har import (
    CHANNELS,
    check_subjects,
    load_subjects,
    window_steps,
)

URL = "https://archive.ics.uci.edu/static/public/780/har70.zip"
SHA256 = "5db89b85c1a4f494f51fcc6661eb2ad41dd7efbc4799c776e794c56fb439e5c3"
SUBJECTS = tuple(str(number) for number in range(501, 519))
CLASSES = {
    1: "walking",
    3: "shuffling",
    4: "stairs_ascending",
    5: "stairs_descending",
    6: "standing",
    7: "sitting",
    8: "lying",
}


@dataclass(kw_only=True)
class HAR70Plus(Panel):
    GROUP = "Health"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "HAR70Plus"
        raw_path: str = "datasets/HAR70Plus/raw"
        input_channels: tuple[str, ...] = CHANNELS
        # Empty reads all 18 subjects.
        subjects: tuple[str, ...] = ()
        test_subjects: tuple[str, ...] = ()
        validation_subjects: tuple[str, ...] = ()
        window_seconds: float = 5.0
        # 0 steps by a whole window.
        stride_seconds: float = 0.0
        input_length: int = 0
        num_classes: int = len(CLASSES)

        def __post_init__(self) -> None:
            check_subjects(
                name="HAR70Plus",
                subjects=SUBJECTS,
                selected=self.subjects,
                test_subjects=self.test_subjects,
                validation_subjects=self.validation_subjects,
            )
            if self.input_channels != CHANNELS:
                raise ValueError("HAR70Plus input_channels are the six accel axes")
            length = window_steps(
                name="HAR70Plus",
                window_seconds=self.window_seconds,
                stride_seconds=self.stride_seconds,
            )
            if self.input_length and self.input_length != length:
                raise ValueError("HAR70Plus input_length follows window_seconds")
            self.input_length = length
            if self.num_classes != len(CLASSES):
                raise ValueError("HAR70Plus num_classes is fixed by the archive")

    @classmethod
    def _subjects(cls, *, config: Config) -> tuple[str, ...]:
        return check_subjects(
            name="HAR70Plus",
            subjects=SUBJECTS,
            selected=config.subjects,
            test_subjects=config.test_subjects,
            validation_subjects=config.validation_subjects,
        )

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [
            Path(config.raw_path) / "archive" / "har70plus" / f"{subject}.csv"
            for subject in cls._subjects(config=config)
        ]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return (
            RemoteFile(path="har70.zip", urls=(URL,), sha256=SHA256, extract="archive"),
        )

    @classmethod
    def load(cls, *, config: Config) -> HAR70Plus:
        subjects = cls._subjects(config=config)
        clients, manifest = load_subjects(
            name="HAR70Plus",
            paths=cls.raw_files(config=config),
            subjects=subjects,
            classes=CLASSES,
            test_subjects=config.test_subjects,
            validation_subjects=config.validation_subjects,
            window_seconds=config.window_seconds,
            stride_seconds=config.stride_seconds,
        )
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields=manifest,
        )
