from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from fixtures.paths import ROOT

from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run


def test_pems08_run_prepares_graph_and_three_clients(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw" / "PEMS08"
    raw.mkdir(parents=True)
    values = np.arange(400 * 3 * 3, dtype=np.float32).reshape(400, 3, 3)
    np.savez(raw / "PEMS08.npz", data=values)
    with (raw / "PEMS08.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("from", "to", "cost"))
        writer.writerows(((0, 1, 1.0), (1, 2, 2.0)))
    config = json.loads(
        (ROOT / "configs/examples/forecasting/PeMS08.json").read_text(encoding="utf-8")
    )
    config["data"]["source"].update(
        raw_path=str(workspace_tmp_path / "raw"), download=False
    )
    config["data"]["partition"]["nodes"] = [0, 1, 2]
    config["data"]["split"].update(input_length=16, output_length=4)
    config["data"]["store"]["root"] = str(workspace_tmp_path / "datasets")
    config["strategy"]["iterations"] = 1
    config["runtime"].update(
        device="cpu", runs_dir=str(workspace_tmp_path / "runs"), save_checkpoints=False
    )
    result = run(experiment=Experiment.from_dict(values=config))
    assert math.isfinite(result.rounds[-1]["generalization_test_pooled_mse"])
    manifest = json.loads((Path(result.run_dir) / "manifest.json").read_text())
    assert len(manifest["clients"]) == 3
    assert len(manifest["graph"]) == 2
    assert manifest["num_nodes"] == 3


def test_pems03_maps_station_ids_and_keeps_its_one_channel(
    workspace_tmp_path: Path,
) -> None:
    from kairots.data.sources.PeMS import PeMS

    raw = workspace_tmp_path / "raw" / "PEMS03"
    raw.mkdir(parents=True)
    np.savez(raw / "PEMS03.npz", data=np.ones((6, 3, 1)))
    (raw / "PEMS03.txt").write_text("317842\n318711\n315955\n", encoding="utf-8")
    (raw / "PEMS03.csv").write_text(
        "from,to,distance\n317842,318711,0.872\n318711,315955,1.322\n",
        encoding="utf-8",
    )
    config = PeMS.Config(variant="PEMS03", raw_path=str(workspace_tmp_path / "raw"))
    assert config.input_channels == ("flow",)
    dataset = PeMS.load(config=config)
    assert dataset.manifest_fields["graph"] == [[0, 1, 0.872], [1, 2, 1.322]]
    frame = dataset.clients[0][1]
    assert frame.columns == ["date", "node", "flow"]
    assert str(frame["date"][0]) == "2018-09-01 00:00:00"


def test_node_concat_makes_every_node_a_flow_channel(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kairots.data.combined.NodeConcat import NodeConcat
    from kairots.data.sources.ETDataset import ETDataset
    from kairots.data.sources.PeMS import PeMS

    raw = workspace_tmp_path / "raw" / "PEMS08"
    raw.mkdir(parents=True)
    values = np.arange(5 * 3 * 3, dtype=np.float32).reshape(5, 3, 3)
    np.savez(raw / "PEMS08.npz", data=values)
    (raw / "PEMS08.csv").write_text("from,to,cost\n0,1,1.0\n", encoding="utf-8")
    monkeypatch.setattr(PeMS, "node_count", classmethod(lambda cls, *, config: 3))
    source = PeMS.Config(variant="PEMS08", raw_path=str(workspace_tmp_path / "raw"))
    config = NodeConcat.Config()
    channels = NodeConcat.channels(config=config, source=source)
    assert channels == ("0/flow", "1/flow", "2/flow")
    ((_, frame),) = NodeConcat.apply(
        config=config, source=source, loaded=PeMS.load(config=source)
    ).clients
    # Rows are time steps; column n is node n's flow, as TSLib's `data[:, :, 0]`.
    assert frame.drop("date").to_numpy().tolist() == values[:, :, 0].tolist()
    with pytest.raises(ValueError, match="declares no node_count"):
        NodeConcat.channels(config=config, source=ETDataset.Config())
