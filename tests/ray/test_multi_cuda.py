"""multi_cuda end to end: clients train in parallel on Ray workers that each hold a GPU."""

import json
from pathlib import Path

import pytest
import torch
from fixtures.synthetic import write_ett_sources

from kairots.__main__ import experiments
from kairots.config.schema import Experiment
from kairots.runtime.orchestrator import run

ROOT = Path(__file__).parents[2]


def test_cli_multi_cuda_on_a_serial_config_runs_on_ray_with_a_gpu_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The example configs name Serial; the CLI override still trains clients in
    # parallel, and the run's config records each worker's GPU.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    path = ROOT / "configs/examples/classification/FjORD-CNN-Handwriting.json"
    ((_, experiment),) = experiments(
        path=str(path), arguments=["--runtime.device", "multi_cuda"]
    )
    runtime = experiment.to_dict()["runtime"]
    assert (runtime["name"], runtime["num_workers"], runtime["num_gpus"]) == (
        "Ray",
        2,
        1.0,
    )
    split = experiments(
        path=str(path),
        arguments=["--runtime.device", "multi_cuda", "--runtime.num_workers", "1"],
    )
    assert split[0][1].runtime.name == "Serial"


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA GPUs")
def test_multi_cuda_trains_every_client_on_a_gpu_in_ray_workers(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    experiment = Experiment.from_dict(
        values={
            "data": {
                "split": {
                    "input_length": 8,
                    "output_length": 3,
                    "ratios": [0.6, 0.2, 0.2],
                    "min_windows": 2,
                },
                "source": {
                    "name": "ETDataset",
                    "variant": "hourly",
                    "raw_path": str(raw),
                    "download": False,
                    "batch_size": 16,
                },
                "store": {"root": str(workspace_tmp_path / "datasets")},
            },
            "strategy": {"name": "FedAvg", "iterations": 1},
            "runtime": {
                "name": "Serial",
                "device": "multi_cuda",
                "runs_dir": str(workspace_tmp_path / "runs"),
            },
        }
    )
    result = run(experiment=experiment)
    run_dir = Path(result.run_dir)
    saved = json.loads((run_dir / "config.json").read_text())["resolved"]["runtime"]
    assert (saved["name"], saved["num_gpus"]) == ("Ray", 1.0)
    clients = [
        json.loads(line)
        for line in (run_dir / "clients.jsonl").read_text().splitlines()
        if line
    ]
    fitted = [client for client in clients if "fit_seconds" in client["timing"]]
    assert fitted
    assert all(client["timing"].get("cuda_memory_bytes", 0) > 0 for client in fitted)
