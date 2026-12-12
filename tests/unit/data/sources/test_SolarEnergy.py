from __future__ import annotations

from pathlib import Path


def test_solar_energy_dates_headerless_plants_every_ten_minutes(
    workspace_tmp_path: Path,
) -> None:
    import gzip

    from kairots.config.schema import Experiment
    from kairots.data.sources.SolarEnergy import PLANTS, SolarEnergy

    rows = [
        ",".join(str(step * 1000 + plant) for plant in range(PLANTS))
        for step in range(3)
    ]
    (workspace_tmp_path / "solar_AL.txt.gz").write_bytes(
        gzip.compress("\n".join(rows).encode())
    )
    ((name, frame),) = SolarEnergy.load(
        config=SolarEnergy.Config(raw_path=str(workspace_tmp_path))
    ).clients
    assert name == "solar_AL" and frame.columns[1:] == [str(p) for p in range(PLANTS)]
    assert [d.minute for d in frame["date"]] == [0, 10, 20]
    assert frame["136"].to_list() == [136.0, 1136.0, 2136.0]
    experiment = Experiment.from_dict(
        values={
            "data": {
                "source": {
                    "name": "SolarEnergy",
                    "raw_path": str(workspace_tmp_path),
                    "combine": "RowConcat",
                }
            }
        }
    )
    assert len(experiment.data.load().clients) == PLANTS
