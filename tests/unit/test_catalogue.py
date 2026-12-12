"""The catalogue page holds one row per registered model, strategy and data source."""

import importlib.util
from pathlib import Path

from kairots.registry import names

_SPEC = importlib.util.spec_from_file_location(
    "catalogue", Path(__file__).parents[2] / "scripts/catalogue.py"
)
assert _SPEC is not None and _SPEC.loader is not None
catalogue = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(catalogue)


def test_catalogue_rows_follow_the_registry_and_docstrings() -> None:
    data = catalogue.build()
    for kind, _, category in catalogue.KINDS:
        rows = [row["name"] for row in data["ALL"] if row["kind"] == kind]
        assert sorted(rows) == sorted(names(category=category))
    # Complexity comes only from the docstring fields.
    assert data["CX"]["Transformer"] == {"t": "L^2", "m": "L^2", "s": "L"}
    assert "PatchTST" in data["CX"] and "Naive" not in data["CX"]
    assert data["DS"]["Electricity"]["F"] == ["cv"]


def test_catalogue_fills_every_template_slot(tmp_path: Path) -> None:
    page = catalogue.fill(data=catalogue.build())
    assert "/*@" not in page
    assert page.count("const ALL=[") == 1


def test_models_that_combine_families_list_each_one() -> None:
    rows = {row["name"]: row for row in catalogue.build()["ALL"]}
    assert rows["CNN3DTransformer"]["family"] == ["Convolutional", "Transformer"]
    assert rows["Transformer"]["family"] == ["Transformer"]
    assert all(
        "Hybrid" not in row["family"] for row in rows.values() if row["kind"] == "Model"
    )
