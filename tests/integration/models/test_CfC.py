from __future__ import annotations

import io
import json
import math
import tarfile
from pathlib import Path

from fixtures.paths import ROOT

from kairots.__main__ import experiments
from kairots.runtime.orchestrator import run


def _raw(*, root: Path) -> None:
    root.mkdir(parents=True)
    for letter, first in (("a", 1), ("b", 6)):
        with tarfile.open(root / f"set-{letter}.tar.gz", "w:gz") as tar:
            for record in range(first, first + 5):
                text = (
                    f"Time,Parameter,Value\n00:00,RecordID,{record}\n00:00,ICUType,3\n"
                    f"00:00,Age,{50 + record}\n00:30,HR,{60 + record}\n"
                    f"01:15,HR,{70 + record}\n02:00,Temp,{36 + record % 2}\n"
                )
                member = tarfile.TarInfo(f"set-{letter}/{record}.txt")
                member.size = len(text.encode())
                tar.addfile(member, io.BytesIO(text.encode()))
        (root / f"Outcomes-{letter}.txt").write_text(
            "RecordID,In-hospital_death\n"
            + "".join(f"{record},{record % 2}\n" for record in range(first, first + 5))
        )


def test_cfc_physionet_config_runs_every_cell(workspace_tmp_path: Path) -> None:
    raw = workspace_tmp_path / "raw"
    _raw(root=raw)
    path = ROOT / "configs/reproduce/CfC/Table5-CfC-PhysioNet.json"
    runs = experiments(path=str(path), arguments=[], seed=0)
    assert [name for name, _ in runs] == [
        f"{cell}/seed0" for cell in ("CfS", "noGate", "CfC", "mmRNN")
    ]
    for _, experiment in runs:
        experiment.data.source.raw_path = str(raw)
        experiment.data.source.download = False
        experiment.data.source.input_channels = ("time", "Age", "HR", "Temp")
        experiment.data.source.input_length = 4
        experiment.model.input_channels = 4
        experiment.model.input_length = 4
        experiment.data.source.batch_size = 4
        experiment.data.store.root = str(workspace_tmp_path / "datasets")
        experiment.strategy.iterations = 2
        experiment.runtime.device = "cpu"
        experiment.runtime.runs_dir = str(workspace_tmp_path / "runs")
        experiment.runtime.save_checkpoints = False
        result = run(experiment=experiment)
        assert math.isfinite(
            result.rounds[-1]["generalization_test_pooled_crossentropy"]
        )
    assert json.loads(path.read_text(encoding="utf-8"))["seeds"] == [0, 1, 2, 3, 4]
