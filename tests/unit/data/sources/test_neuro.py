import importlib
import io
import pickle
import tarfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from kairots._docs import header
from kairots.data import sources
from kairots.data._download import extract_archive
from kairots.data.sources._edf import read_annotations, read_edf
from kairots.data.sources._pickle import load_restricted_pickle
from kairots.data.sources.EEGMAT import CHANNELS as EEGMAT_CHANNELS
from kairots.data.sources.EEGMAT import EEGMAT
from kairots.data.sources.RadioML import CLASSES as RADIOML_CLASSES
from kairots.data.sources.RadioML import RadioML
from kairots.data.sources.SleepEDF import SleepEDF


def write_edf(
    path: Path,
    *,
    labels: list[str],
    samples: list[int],
    records: int,
    duration: float,
    fill: int = 10,
    annotations: bytes = b"",
) -> None:
    """A minimal EDF file with constant digital values."""
    count = len(labels)
    head = bytearray(b" " * (256 * (count + 1)))
    head[0:8] = b"0       "
    head[236:244] = f"{records:<8}".encode()
    head[244:252] = f"{duration:<8}".encode()
    head[252:256] = f"{count:<4}".encode()

    def field(offset: int, width: int, values: list[str]) -> None:
        start = 256 + offset * count
        for index, value in enumerate(values):
            head[start + index * width : start + (index + 1) * width] = (
                f"{value:<{width}}"[:width].encode()
            )

    field(0, 16, labels)
    field(104, 8, ["-100"] * count)
    field(112, 8, ["100"] * count)
    field(120, 8, ["-1000"] * count)
    field(128, 8, ["1000"] * count)
    field(216, 8, [str(value) for value in samples])
    body = bytearray()
    for _ in range(records):
        for label, width in zip(labels, samples, strict=True):
            if label == "EDF Annotations":
                raw = annotations[: width * 2].ljust(width * 2, b"\x00")
                body += raw
            else:
                body += np.full(width, fill, dtype="<i2").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(head) + bytes(body))


def test_edf_reader_scales_and_annotations(tmp_path: Path) -> None:
    path = tmp_path / "a.edf"
    write_edf(
        path,
        labels=["EEG Fp1", "EEG Fp2", "EDF Annotations"],
        samples=[4, 4, 20],
        records=2,
        duration=1.0,
        fill=500,
        annotations=b"+0\x14\x14\x00+0\x152\x14Sleep stage W\x14\x00",
    )
    values, rate = read_edf(path=path, channels=("EEG Fp1", "EEG Fp2"))
    assert rate == 4.0
    assert values.shape == (8, 2)
    # Digital 500 of [-1000, 1000] maps to physical 50 of [-100, 100].
    assert values[0].tolist() == [50.0, 50.0]
    # The writer repeats the annotation in both records.
    assert read_annotations(path=path) == [(0.0, 2.0, "Sleep stage W")] * 2
    with pytest.raises(ValueError, match="missing EDF channels"):
        read_edf(path=path, channels=("EEG Cz",))


def write_sums(root: Path, names: list[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "SHA256SUMS.txt").write_text(
        "".join(f"{'0' * 64} {name}\n" for name in names), encoding="utf-8"
    )


def test_eegmat_declaration_and_load(tmp_path: Path) -> None:
    config = EEGMAT.Config(
        raw_path=str(tmp_path),
        subjects=("Subject00", "Subject01"),
        test_subjects=("Subject01",),
        window_seconds=0.01,
    )
    assert config.input_length == 5
    assert config.num_classes == 2
    write_sums(
        tmp_path,
        ["subject-info.csv"]
        + [f"Subject0{index}_{part}.edf" for index in range(2) for part in (1, 2)],
    )
    remotes = EEGMAT.remote_files(config=config)
    assert [remote.path for remote in remotes][0] == "subject-info.csv"
    assert remotes[1].urls == (
        "https://physionet.org/files/eegmat/1.0.0/Subject00_1.edf",
    )
    (tmp_path / "subject-info.csv").write_text(
        "Subject,Age,Gender,Recording year,Number of subtractions,Count quality\n"
        "Subject00,21,F,2011,9.7,0\nSubject01,18,F,2011,29.35,1\n",
        encoding="utf-8",
    )
    labels = [f"EEG {channel}" for channel in EEGMAT_CHANNELS]
    for subject in ("Subject00", "Subject01"):
        for part in (1, 2):
            write_edf(
                tmp_path / f"{subject}_{part}.edf",
                labels=labels,
                samples=[500] * len(labels),
                records=1,
                duration=1.0,
            )
    data = EEGMAT.load(config=config)
    assert [name for name, _ in data.clients] == ["Subject00", "Subject01"]
    first, second = (frame for _, frame in data.clients)
    # 500 steps at a 5-step window: 100 windows per recording, two labels.
    assert first.height == 200 * 5
    assert first.get_column("label").unique().sort().to_list() == [0, 1]
    assert set(first.get_column("fold")) == {"train"}
    assert set(second.get_column("fold")) == {"test"}
    assert data.manifest_fields["count_quality"] == {
        "Subject00": 0,
        "Subject01": 1,
    }
    with pytest.raises(ValueError, match="unknown EEGMAT subjects"):
        EEGMAT.Config(subjects=("Subject99",))


def test_sleepedf_declaration_and_load(tmp_path: Path) -> None:
    config = SleepEDF.Config(
        raw_path=str(tmp_path), recordings=("SC4001",), trim_wake=True
    )
    assert config.input_length == 3000
    assert config.num_classes == 5
    write_sums(
        tmp_path,
        [
            "sleep-cassette/SC4001E0-PSG.edf",
            "sleep-cassette/SC4001EC-Hypnogram.edf",
        ],
    )
    remotes = SleepEDF.remote_files(config=config)
    assert [remote.path for remote in remotes] == [
        "sleep-cassette/SC4001E0-PSG.edf",
        "sleep-cassette/SC4001EC-Hypnogram.edf",
    ]
    # 100 epochs of 30 seconds, so trimming keeps 60 wake epochs either side.
    write_edf(
        tmp_path / "sleep-cassette/SC4001E0-PSG.edf",
        labels=["EEG Fpz-Cz", "EEG Pz-Oz"],
        samples=[3000, 3000],
        records=100,
        duration=30.0,
    )
    annotations = (
        b"+0\x14\x14\x00"
        b"+0\x151800\x14Sleep stage W\x14\x00"
        b"+1800\x1530\x14Sleep stage 3\x14\x00"
        b"+1830\x1530\x14Sleep stage ?\x14\x00"
        b"+1860\x151140\x14Sleep stage W\x14\x00"
    )
    write_edf(
        tmp_path / "sleep-cassette/SC4001EC-Hypnogram.edf",
        labels=["EDF Annotations"],
        samples=[200],
        records=1,
        duration=0.0,
        annotations=annotations,
    )
    data = SleepEDF.load(config=config)
    ((name, frame),) = data.clients
    assert name == "00"
    # Epochs 0-59 wake, 60 is n3, 61 drops, 62-99 wake; trim keeps all here
    # because the wake margin reaches both ends of this short recording.
    assert frame.height == 99 * 3000
    assert frame.get_column("label").unique().sort().to_list() == [0, 4]
    assert data.manifest_fields["label_counts"] == {"wake": 98, "n3": 1}
    assert data.manifest_fields["epochs_per_recording"] == {"SC4001": 99}
    typo = SleepEDF.Config(
        raw_path=str(tmp_path), recordings=("SC4001",), test_subjects=("01",)
    )
    with pytest.raises(ValueError, match="not among the loaded"):
        SleepEDF.raw_files(config=typo)


def write_radioml_tar(path: Path, groups: dict) -> None:
    payload = pickle.dumps(groups, protocol=0)
    with tarfile.open(path, "w:bz2") as bundle:
        info = tarfile.TarInfo("RML2016.10a_dict.pkl")
        info.size = len(payload)
        bundle.addfile(info, io.BytesIO(payload))


def test_radioml_load_and_missing_archive(tmp_path: Path) -> None:
    config = RadioML.Config(raw_path=str(tmp_path), snrs=(0,), max_per_group=5)
    assert config.input_length == 128
    assert config.num_classes == 11
    (remote,) = RadioML.remote_files(config=config)
    assert remote.path == "RML2016.10a.tar.bz2" and remote.md5
    with pytest.raises(FileNotFoundError, match="place the DeepSig file"):
        RadioML.load(config=config)
    groups = {
        (modulation, 0): np.zeros((5, 2, 128), dtype=np.float32)
        for modulation in RADIOML_CLASSES
    }
    write_radioml_tar(tmp_path / "RML2016.10a.tar.bz2", groups)
    data = RadioML.load(config=config)
    ((name, frame),) = data.clients
    assert name == "0dB"
    assert frame.height == 11 * 5 * 128
    folds = frame.group_by("fold").len().sort("fold")
    # Sorted by fold name: test first, then train.
    assert folds.get_column("len").to_list() == [11 * 128, 11 * 4 * 128]
    assert data.manifest_fields["examples_per_snr"] == {"0dB": 55}
    # The manual archive stays in place after unpacking.
    assert (tmp_path / "RML2016.10a.tar.bz2").is_file()


def test_restricted_pickle_refuses_code(tmp_path: Path) -> None:
    path = tmp_path / "evil.pkl"
    path.write_bytes(b"cos\nsystem\n(S'echo hi'\ntR.")
    with pytest.raises(ValueError, match="refused pickle global os.system"):
        load_restricted_pickle(path=path)
    good = tmp_path / "good.pkl"
    good.write_bytes(pickle.dumps({("BPSK", 0): np.ones((2, 2, 3))}, protocol=0))
    loaded = load_restricted_pickle(path=good)
    assert loaded[("BPSK", 0)].shape == (2, 2, 3)


def test_tar_extract_refuses_escape_and_links(tmp_path: Path) -> None:
    escape = tmp_path / "escape.tar.bz2"
    with tarfile.open(escape, "w:bz2") as bundle:
        info = tarfile.TarInfo("../evil.txt")
        info.size = 1
        bundle.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="escapes target"):
        extract_archive(archive=escape, directory=tmp_path / "out1")
    link = tmp_path / "link.tar.bz2"
    with tarfile.open(link, "w:bz2") as bundle:
        info = tarfile.TarInfo("link.txt")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        bundle.addfile(info)
    with pytest.raises(ValueError, match="not a plain file"):
        extract_archive(archive=link, directory=tmp_path / "out2")
    good = tmp_path / "good.tar.gz"
    with tarfile.open(good, "w:gz") as bundle:
        info = tarfile.TarInfo("inner/data.txt")
        info.size = 2
        bundle.addfile(info, io.BytesIO(b"ok"))
    out = extract_archive(archive=good, directory=tmp_path / "out3")
    assert (out / "inner/data.txt").read_text() == "ok"


def test_neuro_sources_registered_with_licence() -> None:
    assert {
        "EEGMAT",
        "SleepEDF",
        "RadioML",
        "Scherer2015",
        "Wang2016",
        "DortmundVital",
        "Miltiadous2023",
        "Kappenman2021",
    } <= set(sources.names())
    assert sources.get(name="EEGMAT") is EEGMAT
    assert sources.get(name="SleepEDF") is SleepEDF
    assert sources.get(name="RadioML") is RadioML
    for name in (
        "EEGMAT",
        "SleepEDF",
        "RadioML",
        "Scherer2015",
        "Wang2016",
        "DortmundVital",
        "Miltiadous2023",
        "Kappenman2021",
    ):
        module = importlib.import_module(f"kairots.data.sources.{name}")
        fields = dict(header(docstring=module.__doc__ or ""))
        assert fields["Licence"]
        assert fields["Download"] in {"Auto", "Manual"}


def test_scherer2015_declaration_and_load(tmp_path: Path) -> None:
    scipy_io = pytest.importorskip("scipy.io")
    from kairots.data.sources.Scherer2015 import CHANNELS as SCHERER_CHANNELS
    from kairots.data.sources.Scherer2015 import Scherer2015

    config = Scherer2015.Config(
        raw_path=str(tmp_path),
        subjects=("A", "C"),
        test_subjects=("C",),
        offset_seconds=0.0,
        window_seconds=0.5,
    )
    assert config.input_length == 128
    assert config.num_classes == 5
    remotes = Scherer2015.remote_files(config=config)
    assert [remote.path for remote in remotes] == ["A.mat", "C.mat"]
    assert remotes[0].urls[0].endswith("/004-2015/A.mat")
    for subject in ("A", "C"):
        sessions = []
        for _ in range(2):
            sessions.append(
                {
                    "X": np.ones((512, len(SCHERER_CHANNELS))),
                    "fs": 256,
                    "trial": np.array([1, 257]),
                    "y": np.array([1, 5]),
                }
            )
        scipy_io.savemat(tmp_path / f"{subject}.mat", {"data": sessions})
    data = Scherer2015.load(config=config)
    assert [name for name, _ in data.clients] == ["A", "C"]
    first, second = (frame for _, frame in data.clients)
    # Two sessions of two trials each, 128 steps per window.
    assert first.height == 4 * 128
    assert first.get_column("label").unique().sort().to_list() == [0, 4]
    assert set(first.get_column("fold")) == {"train"}
    assert set(second.get_column("fold")) == {"test"}
    assert data.manifest_fields["trials_per_subject"] == {"A": 4, "C": 4}
    with pytest.raises(ValueError, match="unknown Scherer2015 subjects"):
        Scherer2015.Config(subjects=("Z",))


def test_mat_reader_refuses_v73(tmp_path: Path) -> None:
    from kairots.data.sources._mat import load_mat

    path = tmp_path / "new.mat"
    path.write_bytes(b"MATLAB 7.3 MAT-file, Platform: GLNXA64".ljust(128))
    with pytest.raises(ValueError, match="v7.3"):
        load_mat(path=path)


def test_wang2016_declaration_and_load(tmp_path: Path) -> None:
    scipy_io = pytest.importorskip("scipy.io")
    from kairots.data.sources.Wang2016 import Wang2016

    config = Wang2016.Config(
        raw_path=str(tmp_path), subjects=("S1",), window_seconds=1.0
    )
    assert config.input_length == 250
    assert config.num_classes == 40
    (remote,) = Wang2016.remote_files(config=config)
    assert remote.path == "S1.mat"
    assert remote.md5 == "281fc8e77da9f1957823624c85b40feb"
    scipy_io.savemat(tmp_path / "S1.mat", {"data": np.zeros((64, 1500, 40, 6))})
    data = Wang2016.load(config=config)
    ((name, frame),) = data.clients
    assert name == "S1"
    assert frame.height == 240 * 250
    assert frame.get_column("label").unique().len() == 40
    with pytest.raises(ValueError, match="past the 6-second epoch"):
        Wang2016.Config(offset_seconds=2.0, window_seconds=5.0)


def test_miltiadous2023_skips_windows_across_a_cut(tmp_path: Path) -> None:
    scipy_io = pytest.importorskip("scipy.io")
    from kairots.data.sources.Miltiadous2023 import CHANNELS as AHEPA_CHANNELS
    from kairots.data.sources.Miltiadous2023 import Miltiadous2023

    config = Miltiadous2023.Config(
        raw_path=str(tmp_path),
        groups=("C", "A"),
        subjects=("sub-001", "sub-037"),
        test_subjects=("sub-037",),
        window_seconds=0.02,
        stride_seconds=0.01,
    )
    assert (config.input_length, config.num_classes) == (10, 2)
    participants, first, second = Miltiadous2023.raw_files(config=config)
    assert Miltiadous2023.remote_files(config=config)[1].urls == (
        "https://s3.amazonaws.com/openneuro.org/ds004504/derivatives/sub-001/eeg/"
        "sub-001_task-eyesclosed_eeg.set",
    )
    participants.write_text(
        "participant_id\tGroup\nsub-001\tA\nsub-037\tC\n", encoding="utf-8"
    )
    signal = np.arange(40, dtype=np.float32) + 100 * np.arange(19)[:, None]
    # The joined pieces meet between steps 14 and 15, which EEGLAB writes as 15.5.
    cut = {"type": "boundary", "latency": 15.5}
    for path, events in ((first, cut), (second, [])):
        path.parent.mkdir(parents=True)
        with path.open("wb") as handle:
            scipy_io.savemat(
                handle,
                {
                    "data": signal,
                    "srate": 500,
                    "chanlocs": np.array(
                        [(channel,) for channel in AHEPA_CHANNELS],
                        dtype=[("labels", object)],
                    ),
                    "event": events,
                },
            )
    data = Miltiadous2023.load(config=config)
    with_cut, whole = (frame for _, frame in data.clients)
    # Starts 0, 5, ..., 30; the window from 10 is the only one across the cut at 15.
    assert data.manifest_fields["windows_per_subject"] == {"sub-001": 6, "sub-037": 7}
    assert with_cut.filter(pl.col("step") == 0).get_column("Fp1").to_list() == [
        0,
        5,
        15,
        20,
        25,
        30,
    ]
    assert with_cut.get_column("label").unique().to_list() == [1]
    assert whole.get_column("label").unique().to_list() == [0]
    assert whole.get_column("fold").unique().to_list() == ["test"]
    assert whole.get_column("Fp2").to_list()[:2] == [100, 101]
    with pytest.raises(ValueError, match="unknown Miltiadous2023 subjects"):
        Miltiadous2023.Config(groups=("C", "A"), subjects=("sub-066",))
    with pytest.raises(ValueError, match="two or three different"):
        Miltiadous2023.Config(groups=("A", "A"))


def test_kappenman2021_keeps_the_trials_of_the_authors(tmp_path: Path) -> None:
    pytest.importorskip("scipy.signal")
    from kairots.data.sources.Kappenman2021 import PROTOCOLS, RECORDED, Kappenman2021

    def kept(*, component: str, events: list[tuple[int, int]]) -> list[tuple[int, int]]:
        return Kappenman2021.trials(events=events, protocol=PROTOCOLS[component])

    # Times are samples at 1024 Hz; a stimulus moves by the 26 ms monitor delay.
    assert kept(
        component="P3",
        events=[
            (0, 11),
            (500, 201),
            (2000, 12),
            (2500, 202),
            (4000, 13),
            (4100, 201),
            (6000, 21),
            (6600, 201),
        ],
    ) == [(26, 1), (6026, 0)]
    assert kept(
        component="MMN", events=[(0, 180), (1, 80), (2, 80), (3, 70), (4, 80)]
    ) == [(2, 0), (3, 1)]
    flankers = [(0, 11), (500, 111), (2000, 22), (2500, 122), (4000, 212)]
    assert kept(component="LRP", events=flankers) == [(500, 0)]
    assert kept(component="ERN", events=flankers) == [(500, 0), (2500, 1)]

    config = Kappenman2021.Config(
        raw_path=str(tmp_path), subjects=("sub-003",), test_subjects=("sub-003",)
    )
    assert Kappenman2021.remote_files(config=config)[0].urls == (
        "https://data.nemar.org/nm000132/v1.1.1/sub-003/eeg/sub-003_task-P3_eeg.fdt",
    )
    signal, events = Kappenman2021.raw_files(config=config)
    signal.parent.mkdir(parents=True)
    # Pz steps up by 8 at the shifted stimulus, over a large offset on every channel.
    values = np.full((4096, len(RECORDED)), 5000, dtype="<f4")
    values[2048:, RECORDED.index("Pz")] += 8
    values.tofile(signal)
    events.write_text(
        f"onset\tsample\tvalue\n0\t{2048 - 26 + 1}\t22\n0\t2600\t201\n",
        encoding="utf-8",
    )
    ((_, frame),) = Kappenman2021.load(config=config).clients
    pz = frame.get_column("Pz").to_numpy()
    assert frame.height == 256
    assert frame.get_column("label").unique().to_list() == [1]
    assert np.abs(pz[:45]).max() < 0.5
    assert np.abs(pz[60:] - 8).max() < 0.5
    assert np.abs(frame.get_column("Cz").to_numpy()).max() < 1e-3
    with pytest.raises(ValueError, match="component is one of"):
        Kappenman2021.Config(component="P300")


def test_dortmundvital_declaration_and_load(tmp_path: Path) -> None:
    from kairots.data.sources.DortmundVital import CHANNELS as DORTMUND_CHANNELS
    from kairots.data.sources.DortmundVital import DortmundVital

    config = DortmundVital.Config(
        raw_path=str(tmp_path),
        subjects=("sub-001", "sub-002"),
        test_subjects=("sub-002",),
        window_seconds=0.01,
    )
    assert config.input_length == 10
    assert config.num_classes == 2
    remotes = DortmundVital.remote_files(config=config)
    assert [remote.path for remote in remotes][0] == "participants.tsv"
    assert remotes[1].urls == (
        "https://s3.amazonaws.com/openneuro.org/ds005385/sub-001/ses-1/eeg/"
        "sub-001_ses-1_task-EyesClosed_acq-pre_eeg.edf",
    )
    (tmp_path / "participants.tsv").write_text(
        "participant_id\tsex\tage\nsub-001\tF\t60\nsub-002\tM\t67\n",
        encoding="utf-8",
    )
    labels = [*DORTMUND_CHANNELS, "Status"]
    for subject in ("sub-001", "sub-002"):
        write_edf(
            tmp_path
            / subject
            / "ses-1"
            / "eeg"
            / f"{subject}_ses-1_task-EyesClosed_acq-pre_eeg.edf",
            labels=labels,
            samples=[1000] * len(labels),
            records=1,
            duration=1.0,
        )
    data = DortmundVital.load(config=config)
    assert [name for name, _ in data.clients] == ["sub-001", "sub-002"]
    first, second = (frame for _, frame in data.clients)
    # 1000 steps at a 10-step window: 100 windows, one sex label per subject.
    assert first.height == 100 * 10
    assert first.get_column("label").unique().to_list() == [0]
    assert second.get_column("label").unique().to_list() == [1]
    assert set(first.get_column("fold")) == {"train"}
    assert set(second.get_column("fold")) == {"test"}
    assert data.manifest_fields["sex"] == {"sub-001": "F", "sub-002": "M"}
    with pytest.raises(ValueError, match="unknown DortmundVital subjects"):
        DortmundVital.Config(subjects=("sub-999",))
    with pytest.raises(ValueError, match="session is 1 or 2"):
        DortmundVital.Config(session=3)
    (tmp_path / "participants.tsv").write_text(
        "participant_id\tsex\tsession2\nsub-001\tF\tyes\nsub-002\tM\tno\n",
        encoding="utf-8",
    )
    returned = DortmundVital.Config(raw_path=str(tmp_path), session=2)
    assert len(DortmundVital.raw_files(config=returned)) == 2
    absent = DortmundVital.Config(
        raw_path=str(tmp_path), session=2, subjects=("sub-002",)
    )
    with pytest.raises(ValueError, match="have no session 2"):
        DortmundVital.raw_files(config=absent)


def test_radioml_2018_hdf5_load_and_missing_archive(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    from kairots.data.sources.RadioML import CLASSES_2018

    config = RadioML.Config(
        raw_path=str(tmp_path), release="2018.01A", snrs=(30,), max_per_group=5
    )
    assert config.input_length == 1024
    assert config.num_classes == 24
    (remote,) = RadioML.remote_files(config=config)
    assert remote.path == "GOLD_XYZ_OSC.0001_1024.hdf5" and remote.sha256
    with pytest.raises(FileNotFoundError, match="place the DeepSig file"):
        RadioML.load(config=config)
    with pytest.raises(ValueError, match="unknown RadioML SNR"):
        RadioML.Config(release="2018.01A", snrs=(31,))
    per_group = 6
    total = len(CLASSES_2018) * per_group
    x_data = np.zeros((total, 1024, 2), dtype=np.float32)
    y_data = np.zeros((total, len(CLASSES_2018)), dtype=np.int8)
    z_data = np.full((total, 1), 30, dtype=np.int8)
    for label in range(len(CLASSES_2018)):
        rows = slice(label * per_group, (label + 1) * per_group)
        x_data[rows, 0, 0] = label
        y_data[rows, label] = 1
    with h5py.File(tmp_path / "GOLD_XYZ_OSC.0001_1024.hdf5", "w") as handle:
        handle.create_dataset("X", data=x_data)
        handle.create_dataset("Y", data=y_data)
        handle.create_dataset("Z", data=z_data)
    # A file already in place is used as it is, with nothing to download.
    assert RadioML.remote_files(config=config) == ()
    RadioML.download(config=config)
    data = RadioML.load(config=config)
    ((name, frame),) = data.clients
    assert name == "30dB"
    # A group keeps its own label: X holds the class index in its first step.
    first = frame.filter(pl.col("step") == 0)
    assert (first.get_column("I") == first.get_column("label")).all()
    config.unit_variance = True
    ((_, frame),) = RadioML.load(config=config).clients
    spread = frame.filter(pl.col("label") == 5).select(
        pl.concat_list("I", "Q").explode().std(ddof=0)
    )
    assert spread.item() == pytest.approx(1, abs=1e-4)
    assert frame.height == 24 * 5 * 1024
    assert frame.get_column("label").unique().sort().to_list() == list(range(24))
    folds = frame.group_by("fold").len().sort("fold")
    assert folds.get_column("len").to_list() == [24 * 1024, 24 * 4 * 1024]
    assert data.manifest_fields["classes"] == CLASSES_2018
    assert data.manifest_fields["examples_per_snr"] == {"30dB": 120}
