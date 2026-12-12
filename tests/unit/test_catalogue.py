"""The catalogue page holds one row per registered model, strategy, data source and metric."""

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
        # Composition sources are dataset settings, not datasets, so they are left out.
        listed = [
            name
            for name in names(category=category)
            if catalogue.info(category=category, name=name).get("GROUP")
            != "Composition"
        ]
        assert sorted(rows) == sorted(listed)
    for setting in ("ColumnConcat", "RowConcat", "NodeConcat", "FeatureJoin"):
        assert setting not in {row["name"] for row in data["ALL"]}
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


def test_metrics_carry_the_review_paper_fields_only_where_it_covers_them() -> None:
    rows = {
        row["name"]: row for row in catalogue.build()["ALL"] if row["kind"] == "Metric"
    }
    assert rows["MASE"]["err"]["type"] == "Scaled"
    assert rows["MASE"]["err"]["src"].startswith("https://arxiv.org/abs/2203.10716")
    assert rows["MSE"]["err"]["opt"] == "Mean"
    assert rows["MSE"]["family"] == ["Point forecast"]
    assert rows["MSE"]["dir"] == "min"
    # The paper covers point-forecast error measures only, so R2 stays blank.
    assert not rows["R2"]["err"]
