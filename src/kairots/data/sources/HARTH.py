"""HARTH (Logacjov et al., UCI 779): free-living activity in Trondheim.

Granularity: 50 Hz
Variates: 6
Clients: 22 subjects
Samples: 6,461,328 steps
Download: Auto

22 subjects wore Axivity AX3 accelerometers on the lower back and right thigh for about two hours of free-living activity.
The activity was annotated from a chest-mounted camera.
Activity codes 1-8 are walking, running, shuffling, stairs ascending, stairs descending, standing, sitting and lying.
Codes 13, 14, 130 and 140 are cycling sitting, cycling standing, and both of those while inactive.
Labels are indices into that ordered class list.
S006 is stored at 100 Hz where the other subjects are 50 Hz; its channels are pair-averaged back to 50 Hz before windowing.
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

URL = "https://archive.ics.uci.edu/static/public/779/harth.zip"
SHA256 = "2ab54d6b11467ddbe998dfb60355f9f1ae181b0af7a89e7c78bb7af2cf16b64a"
SUBJECTS = (
    "S006",
    "S008",
    "S009",
    "S010",
    "S012",
    "S013",
    "S014",
    "S015",
    "S016",
    "S017",
    "S018",
    "S019",
    "S020",
    "S021",
    "S022",
    "S023",
    "S024",
    "S025",
    "S026",
    "S027",
    "S028",
    "S029",
)
CLASSES = {
    1: "walking",
    2: "running",
    3: "shuffling",
    4: "stairs_ascending",
    5: "stairs_descending",
    6: "standing",
    7: "sitting",
    8: "lying",
    13: "cycling_sit",
    14: "cycling_stand",
    130: "cycling_sit_inactive",
    140: "cycling_stand_inactive",
}
# Stored at 100 Hz; pair-averaged to the shared 50 Hz on load.
DOWNSAMPLE = {"S006": 2}


@dataclass(kw_only=True)
class HARTH(Panel):
    GROUP = "Health"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "HARTH"
        raw_path: str = "datasets/HARTH/raw"
        input_channels: tuple[str, ...] = CHANNELS
        # Empty reads all 22 subjects.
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
                name="HARTH",
                subjects=SUBJECTS,
                selected=self.subjects,
                test_subjects=self.test_subjects,
                validation_subjects=self.validation_subjects,
            )
            if self.input_channels != CHANNELS:
                raise ValueError("HARTH input_channels are the six accel axes")
            length = window_steps(
                name="HARTH",
                window_seconds=self.window_seconds,
                stride_seconds=self.stride_seconds,
            )
            if self.input_length and self.input_length != length:
                raise ValueError("HARTH input_length follows window_seconds")
            self.input_length = length
            if self.num_classes != len(CLASSES):
                raise ValueError("HARTH num_classes is fixed by the archive")

    @classmethod
    def _subjects(cls, *, config: Config) -> tuple[str, ...]:
        return check_subjects(
            name="HARTH",
            subjects=SUBJECTS,
            selected=config.subjects,
            test_subjects=config.test_subjects,
            validation_subjects=config.validation_subjects,
        )

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [
            Path(config.raw_path) / "archive" / "harth" / f"{subject}.csv"
            for subject in cls._subjects(config=config)
        ]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return (
            RemoteFile(path="harth.zip", urls=(URL,), sha256=SHA256, extract="archive"),
        )

    @classmethod
    def load(cls, *, config: Config) -> HARTH:
        subjects = cls._subjects(config=config)
        clients, manifest = load_subjects(
            name="HARTH",
            paths=cls.raw_files(config=config),
            subjects=subjects,
            classes=CLASSES,
            test_subjects=config.test_subjects,
            validation_subjects=config.validation_subjects,
            window_seconds=config.window_seconds,
            stride_seconds=config.stride_seconds,
            downsample=DOWNSAMPLE,
        )
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields=manifest,
        )
