from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import numpy as np
from fixtures.paths import ROOT

from kairots.config.schema import Experiment
from kairots.data.sources.CHBMIT import CHANNELS, CHBMIT
from kairots.runtime.orchestrator import run

SECONDS = 40


def _write_edf(*, path: Path, labels: list[str], seed: int) -> np.ndarray:
    """One-second records of 256 samples; physical = digital / 10 + 0.5."""
    count = len(labels)
    digital = np.random.default_rng(seed).integers(
        -1000, 1000, size=(SECONDS, count, 256), dtype=np.int16
    )

    def fields(*, values: list[str], width: int) -> bytes:
        return b"".join(value.ljust(width).encode() for value in values)

    header = (
        b" " * 236
        + str(SECONDS).ljust(8).encode()
        + b"1".ljust(8)
        + str(count).ljust(4).encode()
    )
    header += (
        fields(values=labels, width=16)
        + b" " * 80 * count
        + b"uV".ljust(8) * count
        + fields(values=["-3276.3"] * count, width=8)
        + fields(values=["3276.3"] * count, width=8)
        + fields(values=["-32768"] * count, width=8)
        + fields(values=["32758"] * count, width=8)
        + b" " * 80 * count
        + fields(values=["256"] * count, width=8)
        + b" " * 32 * count
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + digital.astype("<i2").tobytes())
    return digital


def _sums(*, raw: Path) -> None:
    """The release's checksum list names the recordings; it is not re-verified once present."""
    (raw / "SHA256SUMS.txt").write_text(
        "".join(
            f"0 {path.relative_to(raw).as_posix()}\n"
            for path in sorted(raw.rglob("*.edf"))
        ),
        encoding="utf-8",
    )


def _raw(*, root: Path) -> Path:
    case = root / "chb23"
    # A repeated label keeps its first signal, as MNE names it T8-P8-0.
    labels = [*CHANNELS[:14], "T8-P8-0", *CHANNELS[15:], "T8-P8-1"]
    _write_edf(path=case / "chb23_06.edf", labels=labels, seed=0)
    _write_edf(path=case / "chb23_08.edf", labels=list(CHANNELS[1:]), seed=1)
    _write_edf(path=case / "chb23_09.edf", labels=labels, seed=2)
    # A seizure-free recording: background only.
    _write_edf(path=case / "chb23_10.edf", labels=labels, seed=5)
    (case / "chb23-summary.txt").write_text(
        "File Name: chb23_06.edf\nNumber of Seizures in File: 1\n"
        "Seizure Start Time: 8 seconds\nSeizure End Time: 20 seconds\n\n"
        "File Name: chb23_08.edf\nNumber of Seizures in File: 1\n"
        "Seizure 1 Start Time: 0 seconds\nSeizure 1 End Time: 4 seconds\n\n"
        "File Name: chb23_09.edf\nNumber of Seizures in File: 1\n"
        "Seizure 1 Start Time: 20 seconds\nSeizure 1 End Time: 30 seconds\n\n"
        "File Name: chb23_10.edf\nNumber of Seizures in File: 0\n",
        encoding="utf-8",
    )
    _sums(raw=root)
    return root


def test_windows_folds_and_balance(workspace_tmp_path: Path) -> None:
    raw = _raw(root=workspace_tmp_path / "raw")
    config = CHBMIT.Config(raw_path=str(raw), cases=("chb23",), download=False)
    source = CHBMIT.load(config=config)
    [(name, frame)] = source.clients
    assert name == "chb23" and config.input_length == 1024
    samples = frame.group_by("sample", maintain_order=True).first()
    counts = samples.group_by("fold", "label").len().sort("fold", "label").rows()
    # chb23_08 lacks FP1-F7 and is skipped; the last ceil(0.2 * 3) seizure file and the files after it are test.
    # Train: seizure windows [8, 20) = 3; test: [20, 28) = 2, [28, 32) crosses and is dropped.
    assert counts == [("test", 0, 2), ("test", 1, 2), ("train", 0, 3), ("train", 1, 3)]
    # The first sample is chb23_06's window [8, 12), its first 18 signals in physical units.
    digital = _write_edf(
        path=workspace_tmp_path / "check.edf", labels=[""] * 19, seed=0
    )
    first = frame.filter(frame["sample"] == 0).sort("step")
    expected = digital[8:12, :18].transpose(0, 2, 1).reshape(-1, 18) * 0.1 + 0.5
    assert np.allclose(first.select(CHANNELS).to_numpy(), expected, atol=1e-3)
    # Background comes from every recording: chb23_09 has 7 non-seizure windows, the seizure-free chb23_10 has 10.
    every = CHBMIT.load(
        config=CHBMIT.Config(
            raw_path=str(raw), cases=("chb23",), download=False, background_ratio=100
        )
    )
    [(_, frame)] = every.clients
    samples = frame.group_by("sample").first()
    assert (
        samples.filter((samples["fold"] == "test") & (samples["label"] == 0)).height
        == 17
    )


def test_federated_run_has_one_client_per_case(workspace_tmp_path: Path) -> None:
    raw = _raw(root=workspace_tmp_path / "raw")
    config = json.loads(
        (ROOT / "configs/examples/classification/CHBMIT.json").read_text(
            encoding="utf-8"
        )
    )
    config["data"]["source"].update(raw_path=str(raw), download=False, cases=["chb23"])
    config["data"]["store"]["root"] = str(workspace_tmp_path / "datasets")
    config["strategy"]["iterations"] = 1
    config["runtime"].update(
        device="cpu", runs_dir=str(workspace_tmp_path / "runs"), save_checkpoints=False
    )
    result = run(experiment=Experiment.from_dict(values=config))
    manifest = json.loads((Path(result.run_dir) / "manifest.json").read_text())
    assert [client["name"] for client in manifest["clients"]] == ["chb23"]
    assert any(
        key.endswith("accuracy") and math.isfinite(value)
        for key, value in result.rounds[-1].items()
        if isinstance(value, float)
    )


def test_convnext_bilstm_loso_config_runs_subject_wise(
    workspace_tmp_path: Path,
) -> None:
    import pytest

    pytest.importorskip("torchvision")
    pytest.importorskip("scipy")
    raw = _raw(root=workspace_tmp_path / "raw")
    # A second subject: chb22 with one seizure recording, wholly the test subject.
    _write_edf(path=raw / "chb22" / "chb22_20.edf", labels=list(CHANNELS), seed=3)
    for record in ("25", "38"):
        _write_edf(
            path=raw / "chb22" / f"chb22_{record}.edf", labels=list(CHANNELS), seed=4
        )
    (raw / "chb22" / "chb22-summary.txt").write_text(
        "".join(
            f"File Name: chb22_{record}.edf\nNumber of Seizures in File: 1\n"
            "Seizure Start Time: 10 seconds\nSeizure End Time: 25 seconds\n\n"
            for record in ("20", "25", "38")
        ),
        encoding="utf-8",
    )
    _sums(raw=raw)
    config = json.loads(
        (
            ROOT / "configs/reproduce/ConvNeXtBiLSTM/Table2-ConvNeXtBiLSTM-LOSO.json"
        ).read_text(encoding="utf-8")
    )
    sweep = config.pop("sweep")
    assert len(sweep[0]["data.source.test_cases"]) == 14
    config.pop("reproduces")
    config["data"]["source"].update(
        raw_path=str(raw),
        download=False,
        cases=["chb22", "chb23"],
        test_cases=["chb22"],
        batch_size=8,
    )
    config["data"]["store"]["root"] = str(workspace_tmp_path / "datasets")
    config["model"]["pretrained"] = False
    config["strategy"]["iterations"] = 1
    config["learner"]["precision"] = "fp32"
    config["runtime"].update(
        device="cpu", runs_dir=str(workspace_tmp_path / "runs"), save_checkpoints=False
    )
    experiment = Experiment.from_dict(values=config)
    source = CHBMIT.load(config=experiment.data.source)
    frames = dict(source.clients)
    # Subject-wise: every chb22 sample is test, every chb23 sample is train.
    assert set(frames["chb22"]["fold"]) == {"test"}
    assert set(frames["chb23"]["fold"]) == {"train"}
    # Five-second windows at 50% overlap, each channel its own sample.
    assert source.input_channels == ("eeg",)
    assert frames["chb23"]["sample"].n_unique() % 18 == 0
    assert frames["chb23"]["step"].max() == 1279
    result = run(experiment=experiment)
    assert math.isfinite(
        result.rounds[-1]["generalization_test_pooled_binarycrossentropy"]
    )


def test_lightweight_tcn_lorco_config_runs_case_wise(workspace_tmp_path: Path) -> None:
    raw = _raw(root=workspace_tmp_path / "raw")
    _write_edf(path=raw / "chb22" / "chb22_20.edf", labels=list(CHANNELS), seed=3)
    (raw / "chb22" / "chb22-summary.txt").write_text(
        "File Name: chb22_20.edf\nNumber of Seizures in File: 1\n"
        "Seizure Start Time: 10 seconds\nSeizure End Time: 25 seconds\n\n",
        encoding="utf-8",
    )
    _sums(raw=raw)
    path = ROOT / "configs/reproduce/LightweightTCN"
    config = json.loads(
        (path / "Table2-LightweightTCN-LORCO.json").read_text(encoding="utf-8")
    )
    assert len(config.pop("sweep")[0]["data.source.test_cases"]) == 24
    config.pop("reproduces")
    config["data"]["source"].update(
        raw_path=str(raw),
        download=False,
        cases=["chb22", "chb23"],
        test_cases=["chb22"],
        batch_size=4,
    )
    # Three windows per class: 15% would leave validation empty.
    config["data"]["split"]["validation_ratio"] = 0.5
    config["data"]["store"]["root"] = str(workspace_tmp_path / "datasets")
    config["strategy"]["iterations"] = 2
    config["runtime"].update(
        device="cpu", runs_dir=str(workspace_tmp_path / "runs"), save_checkpoints=False
    )
    experiment = Experiment.from_dict(values=config)
    frames = dict(CHBMIT.load(config=experiment.data.source).clients)
    assert set(frames["chb22"]["fold"]) == {"test"}
    # Raw 8 s windows of all 18 channels.
    assert frames["chb23"]["step"].max() == 2047
    result = run(experiment=experiment)
    assert math.isfinite(
        result.rounds[-1]["generalization_test_pooled_binarycrossentropy"]
    )


def test_stasnn_cross_patient_config_runs_with_22_channels(
    workspace_tmp_path: Path,
) -> None:
    path = ROOT / "configs/reproduce/STASNN"
    config = json.loads(
        (path / "Table7-STASNN-CrossPatient.json").read_text(encoding="utf-8")
    )
    montage = config["data"]["source"]["montage"]
    raw = workspace_tmp_path / "raw"
    for case, seed in (("chb22", 3), ("chb23", 4)):
        _write_edf(path=raw / case / f"{case}_01.edf", labels=montage, seed=seed)
        (raw / case / f"{case}-summary.txt").write_text(
            f"File Name: {case}_01.edf\nNumber of Seizures in File: 1\n"
            "Seizure Start Time: 10 seconds\nSeizure End Time: 25 seconds\n\n",
            encoding="utf-8",
        )
    # A recording lacking the paper's extra channels is skipped.
    _write_edf(path=raw / "chb23" / "chb23_02.edf", labels=list(CHANNELS), seed=5)
    _sums(raw=raw)
    assert len(config.pop("sweep")[0]["data.source.test_cases"]) == 24
    config.pop("reproduces")
    config["data"]["source"].update(
        raw_path=str(raw),
        download=False,
        cases=["chb22", "chb23"],
        test_cases=["chb22"],
        batch_size=8,
    )
    config["data"]["store"]["root"] = str(workspace_tmp_path / "datasets")
    config["strategy"]["iterations"] = 2
    config["runtime"].update(
        device="cpu", runs_dir=str(workspace_tmp_path / "runs"), save_checkpoints=False
    )
    experiment = Experiment.from_dict(values=config)
    frames = dict(CHBMIT.load(config=experiment.data.source).clients)
    train = frames["chb23"]
    # 1 s windows every 0.5 s: 29 inside the 15 s seizure, as many background.
    assert train["step"].max() == 255 and train["sample"].n_unique() == 58
    window = train.filter(train["sample"] == train["sample"].min())
    # Each window is z-scored on its own.
    assert abs(cast(float, window["FT9-FT10"].mean())) < 1e-4
    result = run(experiment=experiment)
    assert math.isfinite(result.rounds[-1]["generalization_test_pooled_crossentropy"])


def test_cnn3d_transformer_prediction_config_labels_preictal_windows(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    # Three 40 s recordings per case, back to back from 23:59:20 (past midnight).
    for case, seed in (("chb14", 1), ("chb15", 4), ("chb16", 7)):
        lines = []
        for index, clock in enumerate(("23:59:20", "24:00:00", "00:00:40")):
            name = f"{case}_0{index + 1}.edf"
            _write_edf(path=raw / case / name, labels=list(CHANNELS), seed=seed + index)
            lines.append(f"File Name: {name}\nFile Start Time: {clock}\n")
            seizures = "1\nSeizure Start Time: 20 seconds\nSeizure End Time: 30 seconds"
            lines.append(
                f"Number of Seizures in File: {seizures if index == 2 else 0}\n\n"
            )
        (raw / case / f"{case}-summary.txt").write_text(
            "".join(lines), encoding="utf-8"
        )
    _sums(raw=raw)
    path = ROOT / "configs/reproduce/CNN3DTransformer"
    config = json.loads(
        (path / "Fig7-CNN3DTransformer-Configurations.json").read_text(encoding="utf-8")
    )
    assert config.pop("sweep")[0]["model.architecture"][0] == "serial"
    config.pop("reproduces")
    # Seizure at 100 s on the case clock: preictal [40, 70) s, interictal before 20 s.
    config["data"]["source"].update(
        raw_path=str(raw),
        download=False,
        cases=["chb14", "chb15", "chb16"],
        validation_cases=["chb15"],
        test_cases=["chb16"],
        horizon_minutes=0.5,
        preictal_minutes=0.5,
        interictal_minutes=80 / 60,
        batch_size=8,
    )
    config["data"]["store"]["root"] = str(workspace_tmp_path / "datasets")
    config["strategy"]["iterations"] = 2
    config["runtime"].update(
        device="cpu", runs_dir=str(workspace_tmp_path / "runs"), save_checkpoints=False
    )
    experiment = Experiment.from_dict(values=config)
    frames = dict(CHBMIT.load(config=experiment.data.source).clients)
    samples = frames["chb14"].group_by("sample").first()
    # All 30 preictal 1 s windows (40-70 s); interictal (0-20 s) caps at 20.
    assert samples.group_by("label").len().sort("label").rows() == [(0, 20), (1, 30)]
    assert set(frames["chb15"]["fold"]) == {"validation"}
    assert set(frames["chb16"]["fold"]) == {"test"}
    result = run(experiment=experiment)
    assert math.isfinite(result.rounds[-1]["generalization_test_pooled_crossentropy"])


def test_notch_resampling_rejection_validation_and_whole_test(
    workspace_tmp_path: Path,
) -> None:
    raw = _raw(root=workspace_tmp_path / "raw")
    options = {"raw_path": str(raw), "cases": ("chb23",), "download": False}
    config = CHBMIT.Config(
        **options, band_pass=(0.5, 40.0), notch_hz=60.0, resample_hz=200
    )
    [(_, frame)] = CHBMIT.load(config=config).clients
    assert config.input_length == 800
    assert frame.group_by("sample").len()["len"].unique().to_list() == [800]
    samples = frame.group_by("sample", maintain_order=True).first()
    counts = samples.group_by("fold", "label").len().sort("fold", "label").rows()
    assert counts == [("test", 0, 2), ("test", 1, 2), ("train", 0, 3), ("train", 1, 3)]
    # Physical values reach about 100 uV, so a 50 uV limit rejects every window.
    assert (
        CHBMIT.load(config=CHBMIT.Config(**options, amplitude_limit=50.0)).clients == []
    )
    kept = CHBMIT.load(config=CHBMIT.Config(**options, amplitude_limit=1000.0))
    # All 10 default windows of 1024 steps survive a 1000 uV limit.
    assert kept.clients[0][1].height == 10 * 1024
    split = CHBMIT.load(
        config=CHBMIT.Config(**options, validation_fraction=0.5, undersample_test=False)
    )
    samples = split.clients[0][1].group_by("sample").first()
    folds = dict(samples.filter(samples["label"] == 1).group_by("fold").len().rows())
    assert folds.get("train", 0) + folds.get("validation", 0) == 3
    # The test fold keeps all 17 background windows, not a balanced draw.
    assert (
        samples.filter((samples["fold"] == "test") & (samples["label"] == 0)).height
        == 17
    )


def _two_cases(*, raw: Path) -> None:
    # Four 40 s recordings back to back; one seizure at 100-105 s on the case clock.
    for case, seed in (("chb14", 1), ("chb15", 5)):
        lines = []
        for index in range(4):
            name = f"{case}_0{index + 1}.edf"
            _write_edf(path=raw / case / name, labels=list(CHANNELS), seed=seed + index)
            clock = f"10:0{index * 40 // 60}:{index * 40 % 60:02d}"
            seizures = "1\nSeizure Start Time: 20 seconds\nSeizure End Time: 25 seconds"
            lines.append(
                f"File Name: {name}\nFile Start Time: {clock}\n"
                f"Number of Seizures in File: {seizures if index == 2 else 0}\n\n"
            )
        (raw / case / f"{case}-summary.txt").write_text(
            "".join(lines), encoding="utf-8"
        )
    _sums(raw=raw)


def test_clsp_reqa_config_runs_across_patients(workspace_tmp_path: Path) -> None:
    raw = workspace_tmp_path / "raw"
    _two_cases(raw=raw)
    path = ROOT / "configs/reproduce/CLSPREQA/Table7-CLSPREQA-CHBMIT.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    folds = config.pop("sweep")[1]["data.source.test_cases"]
    # All 24 cases once; chb01 and chb21 are one patient, so they share a fold.
    assert sorted(case for fold in folds for case in fold) == sorted(
        CHBMIT.Config.CASES
    )
    assert any({"chb01", "chb21"} <= set(fold) for fold in folds)
    config.pop("reproduces")
    config["data"]["source"].update(
        raw_path=str(raw),
        download=False,
        cases=["chb14", "chb15"],
        test_cases=["chb15"],
        preictal_minutes=0.5,
        postictal_minutes=0.5,
        background_ratio=100,
        batch_size=4,
    )
    config["data"]["store"]["root"] = str(workspace_tmp_path / "datasets")
    config["model"].update(mamba_layers=1, embedding=50)
    config["strategy"]["iterations"] = 1
    config["runtime"].update(
        device="cpu", runs_dir=str(workspace_tmp_path / "runs"), save_checkpoints=False
    )
    experiment = Experiment.from_dict(values=config)
    frames = dict(CHBMIT.load(config=experiment.data.source).clients)
    train = frames["chb14"]
    samples = train.group_by("sample").first()
    # Preictal [70, 100) s: 3 windows. The seizure and its postictal span drop everything to 135 s.
    # Interictal: 7 windows before 70 s and 2 from 140 s on.
    assert samples.group_by("label").len().sort("label").rows() == [(0, 9), (1, 3)]
    # 10 s at 200 Hz, each channel of each window z-scored.
    window = train.filter(train["sample"] == train["sample"].min())
    assert window.height == 2000
    values = window.select(CHANNELS[:16]).to_numpy()
    assert np.allclose(values.mean(axis=0), 0, atol=1e-4)
    assert np.allclose(values.std(axis=0), 1, atol=1e-3)
    assert set(frames["chb15"]["fold"]) == {"test"}
    result = run(experiment=experiment)
    for metric in ("auroc", "ece", "brierscore"):
        assert math.isfinite(result.rounds[-1][f"generalization_test_pooled_{metric}"])


def test_cg_mambanet_config_runs_across_patients(workspace_tmp_path: Path) -> None:
    raw = workspace_tmp_path / "raw"
    _two_cases(raw=raw)
    directory = ROOT / "configs/reproduce/CGMambaNet"
    for name, patients in (("CHBMIT", 22), ("SIENA", 6)):
        path = directory / f"Table8-CGMambaNet-{name}.json"
        values = json.loads(path.read_text(encoding="utf-8"))
        # Every patient of the cohort is held out once.
        cases = [[case] for case in values["data"]["source"]["cases"]]
        assert values["sweep"][1]["data.source.test_cases"] == cases
        assert len(cases) == patients
    path = directory / "Table8-CGMambaNet-CHBMIT.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config.pop("sweep")
    config.pop("reproduces")
    config["data"]["source"].update(
        raw_path=str(raw),
        download=False,
        cases=["chb14", "chb15"],
        test_cases=["chb15"],
        preictal_minutes=0.5,
        interictal_minutes=0.5,
        validation_fraction=0.4,
        batch_size=4,
    )
    config["data"]["store"]["root"] = str(workspace_tmp_path / "datasets")
    config["model"].update(mamba_layers=1, embedding=50)
    config["strategy"]["iterations"] = 2
    config["scheduler"]["warmup_iterations"] = 1
    config["runtime"].update(
        device="cpu", runs_dir=str(workspace_tmp_path / "runs"), save_checkpoints=False
    )
    experiment = Experiment.from_dict(values=config)
    test = dict(CHBMIT.load(config=experiment.data.source).clients)["chb15"]
    # The held-out patient keeps every window; interictal is 30 s clear of the seizure.
    counts = test.group_by("sample").first().group_by("label").len().sort("label")
    assert counts.rows() == [(0, 9), (1, 3)]
    result = run(experiment=experiment)
    assert math.isfinite(result.rounds[-1]["generalization_test_pooled_auroc"])
