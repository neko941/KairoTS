"""DeepSig RadioML: synthetic I/Q modulation classification, one client per SNR.

Title: Over-the-Air Deep Learning Based Radio Signal Classification
Authors: O'Shea et al.
Venue: IEEE Journal of Selected Topics in Signal Processing, 2018
DOI: 10.1109/JSTSP.2018.2797022
Preprint: arXiv:1712.04578v1
Code: none
ID: 3107107
Family: Data > Source
Tasks: Classification
Granularity: 128 or 1024 steps
Variates: 2
Clients: 20 or 26 SNR values
Samples: 220,000 or 2,555,904 examples
Download: Auto
Licence: CC BY-NC-SA 4.0

Each example is in-phase and quadrature steps of one modulation at one SNR.
The header names the paper of the 2018.01A release; 2016.10A comes from "Radio Machine Learning Dataset Generation with GNU Radio" (GNU Radio Conference 2016).
The 2016.10A release holds 11 modulations at SNR -20 to 18 dB, 128 steps each, in a pickle dictionary inside `RML2016.10a.tar.bz2`.
The 2018.01A release holds 24 modulations at SNR -20 to 30 dB, 1024 steps each, in `2018.01.OSC.0001_1024x2M.h5.tar.gz`.
Its HDF5 file `GOLD_XYZ_OSC.0001_1024.hdf5` has datasets `X` (examples, 1024, 2), `Y` (one-hot modulation) and `Z` (SNR).
The extracted `.hdf5` file placed in `raw_path` is read as well.
Its shipped `classes.txt` lists the modulations in the wrong one-hot order, so the class order here follows the paper.
The signals agree with the paper.
Index 21, which `classes.txt` calls AM-DSB-WC, has the constant envelope of FM, and indices 0 to 3 are the real-valued ASK and BPSK.
Signal power differs by class in 2018.01A: at 30 dB most classes have unit power, the ASK classes 2 to 4, and the two AM-SSB classes about 70 and 150.
`unit_variance` divides each example by its own standard deviation, as the paper does before its networks.
It is off by default, which keeps the released values.
Reading 2018.01A needs `h5py` from the `signal` extra: `pip install kairots[signal]`.
DeepSig states that these early datasets have several known errata and are no longer supported.
DeepSig asks for contact details before serving the archives, so the first use downloads public copies under the same licence, pinned by checksum.
The 2016.10A copy is Zenodo record 18397070 (213 MB), which its uploader re-saved in a newer pickle format and reports as bit-identical.
The 2018.01A copy is the extracted HDF5 file on Hugging Face (21.4 GB), whose layout, labels and signals were checked against the paper.
DeepSig publishes no checksums, so neither copy can be compared with its own files.
A DeepSig archive placed in `raw_path` by hand is used instead of a download.
The archive unpacks beside itself and the 2016 pickle is read with a restricted unpickler.
The releases define no split, so every fifth example of each modulation and SNR is test, which is a gray area.
That is the 80/20 share the paper uses for its over-the-air recordings, which are not in the release.
`snrs` narrows the loaded SNR values, and `max_per_group` caps each modulation and SNR group.
The full 2018.01A release is about 21 GB of float32, so narrow `snrs` or cap `max_per_group` before loading it.
Only the selected examples are read from the file.
The 2016.04C release is not read yet.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from kairots.data._download import RemoteFile, extract_archive
from kairots.data.kinds.Panel import Panel
from kairots.data.sources._panel import panel_client
from kairots.data.sources._pickle import load_restricted_pickle

CHANNELS = ("I", "Q")
CLASSES = [
    "8PSK",
    "AM-DSB",
    "AM-SSB",
    "BPSK",
    "CPFSK",
    "GFSK",
    "PAM4",
    "QAM16",
    "QAM64",
    "QPSK",
    "WBFM",
]
SNRS = tuple(range(-20, 20, 2))
ARCHIVE = "RML2016.10a.tar.bz2"

# Paper order, not the shipped classes.txt order (known erratum).
CLASSES_2018 = [
    "OOK",
    "4ASK",
    "8ASK",
    "BPSK",
    "QPSK",
    "8PSK",
    "16PSK",
    "32PSK",
    "16APSK",
    "32APSK",
    "64APSK",
    "128APSK",
    "16QAM",
    "32QAM",
    "64QAM",
    "128QAM",
    "256QAM",
    "AM-SSB-WC",
    "AM-SSB-SC",
    "AM-DSB-WC",
    "AM-DSB-SC",
    "FM",
    "GMSK",
    "OQPSK",
]
SNRS_2018 = tuple(range(-20, 32, 2))
ARCHIVE_2018 = "2018.01.OSC.0001_1024x2M.h5.tar.gz"
HDF5_2018 = "GOLD_XYZ_OSC.0001_1024.hdf5"

REMOTES = {
    "2016.10A": RemoteFile(
        path=ARCHIVE,
        urls=(f"https://zenodo.org/api/records/18397070/files/{ARCHIVE}/content",),
        md5="ffedb2c24e33b826d3d0df4aa8f32c1b",
    ),
    "2018.01A": RemoteFile(
        path=HDF5_2018,
        urls=(
            "https://huggingface.co/datasets/Katherinezml/RML2018.01A/resolve/"
            "61b7380d05fb9174aaa430115d35af3b1b429ccb/"
            f"2018.01.OSC.0001_1024x2M.h5/2018.01/{HDF5_2018}",
        ),
        sha256="e3dd0bef66a3426959ee66a1709a8c0a95d4f8395d18aaf6f1214bdbc763bd38",
    ),
}

RELEASES = {
    "2016.10A": (CLASSES, SNRS, 128),
    "2018.01A": (CLASSES_2018, SNRS_2018, 1024),
}


@dataclass(kw_only=True)
class RadioML(Panel):
    GROUP = "Radio"
    EXTRA = "signal"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "RadioML"
        raw_path: str = "datasets/RadioML/raw"
        input_channels: tuple[str, ...] = CHANNELS
        release: Literal["2016.10A", "2018.01A"] = "2016.10A"
        # Empty reads every SNR of the release.
        snrs: tuple[int, ...] = ()
        # 0 keeps every example of a modulation and SNR group.
        max_per_group: int = 0
        # Divide each example by its own standard deviation, as the 2018 paper does.
        unit_variance: bool = False
        # 0 takes the release value: 128 or 1024 steps, 11 or 24 classes.
        input_length: int = 0
        num_classes: int = 0

        def __post_init__(self) -> None:
            classes, snrs, steps = RELEASES[self.release]
            if self.input_channels != CHANNELS:
                raise ValueError("RadioML input_channels are I and Q")
            unknown = set(self.snrs) - set(snrs)
            if unknown:
                raise ValueError(f"unknown RadioML SNR values {sorted(unknown)}")
            if self.max_per_group < 0:
                raise ValueError("RadioML max_per_group cannot be negative")
            if self.input_length == 0:
                self.input_length = steps
            elif self.input_length != steps:
                raise ValueError(
                    f"RadioML {self.release} input_length is fixed at {steps} steps"
                )
            if self.num_classes == 0:
                self.num_classes = len(classes)
            elif self.num_classes != len(classes):
                raise ValueError(
                    f"RadioML {self.release} num_classes is fixed at {len(classes)}"
                )

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        root = Path(config.raw_path)
        if config.release == "2016.10A":
            return [root / ARCHIVE]
        placed, archive = root / HDF5_2018, root / ARCHIVE_2018
        return [archive if archive.is_file() and not placed.is_file() else placed]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        # A DeepSig file placed by hand stays in use, whatever its checksum.
        if cls.raw_files(config=config)[0].is_file():
            return ()
        return (REMOTES[config.release],)

    @classmethod
    def _missing_error(cls, *, config: Config) -> FileNotFoundError:
        archive = cls.raw_files(config=config)[0]
        return FileNotFoundError(
            f"RadioML file does not exist: {archive}. "
            "Set data.source.download to true, or place the DeepSig file there."
        )

    @classmethod
    def _pickle_path(cls, *, config: Config) -> Path:
        root = Path(config.raw_path)
        archive = root / ARCHIVE
        unpacked = root / "archive"
        if not unpacked.is_dir():
            if not archive.is_file():
                raise cls._missing_error(config=config)
            extract_archive(archive=archive, directory=unpacked)
        pickles = sorted(unpacked.rglob("*.pkl"))
        if len(pickles) != 1:
            raise ValueError(
                f"RadioML archive holds {len(pickles)} pickle files, expected one"
            )
        return pickles[0]

    @classmethod
    def _hdf5_path(cls, *, config: Config) -> Path:
        root = Path(config.raw_path)
        placed = root / HDF5_2018
        if placed.is_file():
            return placed
        archive = root / ARCHIVE_2018
        unpacked = root / "archive-2018.01A"
        if not unpacked.is_dir():
            if not archive.is_file():
                raise cls._missing_error(config=config)
            extract_archive(archive=archive, directory=unpacked)
        files = sorted(unpacked.rglob("*.hdf5")) + sorted(unpacked.rglob("*.h5"))
        if len(files) != 1:
            raise ValueError(
                f"RadioML archive holds {len(files)} HDF5 files, expected one"
            )
        return files[0]

    @classmethod
    def load(cls, *, config: Config) -> RadioML:
        if config.release == "2018.01A":
            return cls._load_2018(config=config)
        return cls._load_2016(config=config)

    @classmethod
    def _load_2016(cls, *, config: Config) -> RadioML:
        groups = load_restricted_pickle(path=cls._pickle_path(config=config))
        if not isinstance(groups, dict):
            raise ValueError("RadioML pickle does not hold a dictionary of groups")
        snrs = config.snrs or SNRS
        clients = []
        counts: dict[str, int] = {}
        sample_id = 0
        for snr in snrs:
            windows = []
            labels = []
            folds = []
            for label, modulation in enumerate(CLASSES):
                key = (modulation, snr)
                if key not in groups:
                    raise ValueError(f"RadioML pickle misses group {key}")
                values = np.asarray(groups[key], dtype=np.float32)
                if values.ndim != 3 or values.shape[1:] != (2, 128):
                    raise ValueError(
                        f"RadioML group {key} has shape {values.shape}, "
                        "expected (examples, 2, 128)"
                    )
                if config.max_per_group:
                    values = values[: config.max_per_group]
                windows.append(
                    cls._scaled(values=values.transpose(0, 2, 1), config=config)
                )
                labels += [label] * len(values)
                folds += [
                    "test" if index % 5 == 4 else "train"
                    for index in range(len(values))
                ]
            stacked = np.concatenate(windows)
            clients.append(
                (
                    f"{snr}dB",
                    panel_client(
                        channels=CHANNELS,
                        windows=stacked,
                        labels=np.array(labels),
                        fold=np.array(folds),
                        first_sample=sample_id,
                    ),
                )
            )
            sample_id += len(labels)
            counts[f"{snr}dB"] = len(labels)
        return cls._panel(config=config, clients=clients, counts=counts, snrs=snrs)

    @classmethod
    def _load_2018(cls, *, config: Config) -> RadioML:
        try:
            import h5py
        except ImportError as error:
            raise ImportError(
                "RadioML 2018.01A is read with h5py: pip install kairots[signal]"
            ) from error
        snrs = config.snrs or SNRS_2018
        clients = []
        counts: dict[str, int] = {}
        sample_id = 0
        with h5py.File(cls._hdf5_path(config=config), "r") as handle:
            missing = {"X", "Y", "Z"} - set(handle)
            if missing:
                raise ValueError(f"RadioML HDF5 misses datasets {sorted(missing)}")
            datasets: list[Any] = [handle[key] for key in "XYZ"]
            x_data, y_data, z_data = datasets
            if x_data.ndim != 3 or x_data.shape[1:] != (1024, 2):
                raise ValueError(
                    f"RadioML X has shape {x_data.shape}, expected (examples, 1024, 2)"
                )
            total = x_data.shape[0]
            if y_data.shape != (total, len(CLASSES_2018)):
                raise ValueError(
                    f"RadioML Y has shape {y_data.shape}, "
                    f"expected ({total}, {len(CLASSES_2018)})"
                )
            if z_data.shape not in {(total,), (total, 1)}:
                raise ValueError(
                    f"RadioML Z has shape {z_data.shape}, expected ({total}, 1)"
                )
            labels_all = np.argmax(np.asarray(y_data), axis=1)
            snrs_all = np.asarray(z_data).reshape(-1).astype(int)
            for snr in snrs:
                windows = []
                labels = []
                folds = []
                for label in range(len(CLASSES_2018)):
                    indices = np.flatnonzero((labels_all == label) & (snrs_all == snr))
                    if len(indices) == 0:
                        raise ValueError(
                            f"RadioML HDF5 misses group ({CLASSES_2018[label]}, {snr})"
                        )
                    if config.max_per_group:
                        indices = indices[: config.max_per_group]
                    # The release stores a group in one block, which reads far faster as a slice.
                    first, last = int(indices[0]), int(indices[-1]) + 1
                    rows = (
                        slice(first, last) if last - first == len(indices) else indices
                    )
                    values = np.asarray(x_data[rows], dtype=np.float32)
                    windows.append(cls._scaled(values=values, config=config))
                    labels += [label] * len(indices)
                    folds += [
                        "test" if index % 5 == 4 else "train"
                        for index in range(len(indices))
                    ]
                stacked = np.concatenate(windows)
                clients.append(
                    (
                        f"{snr}dB",
                        panel_client(
                            channels=CHANNELS,
                            windows=stacked,
                            labels=np.array(labels),
                            fold=np.array(folds),
                            first_sample=sample_id,
                        ),
                    )
                )
                sample_id += len(labels)
                counts[f"{snr}dB"] = len(labels)
        return cls._panel(config=config, clients=clients, counts=counts, snrs=snrs)

    @staticmethod
    def _scaled(*, values: np.ndarray, config: Config) -> np.ndarray:
        """`(examples, steps, 2)` values, each example at unit variance when asked."""
        if not config.unit_variance:
            return values
        spread = values.std(axis=(1, 2), keepdims=True)
        return values / np.where(spread > 0, spread, 1)

    @classmethod
    def _panel(
        cls, *, config: Config, clients: list, counts: dict, snrs: tuple[int, ...]
    ) -> RadioML:
        classes = RELEASES[config.release][0]
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "raw_files": [str(path) for path in cls.raw_files(config=config)],
                "classes": classes,
                "release": config.release,
                "unit_variance": config.unit_variance,
                "snrs": list(snrs),
                "examples_per_snr": counts,
            },
        )
