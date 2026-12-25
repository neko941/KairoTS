"""Component pages and the catalogue agree with the code they are generated from."""

import importlib.util
import re
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import pytest

from kairots._docs import complexity_errors
from kairots._facts import Facts, category_facts, component_facts, settings
from kairots.registry import catalog, compatible, get, names

ROOT = Path(__file__).parents[2]
VERSION_LABEL = re.compile(
    r"\b(?:added|new) in (?:v\d|version|KairoTS)|\bsince v\d|KairoTS v\d", re.I
)


def _load(*, path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


pages = _load(path="docs/_pages.py")
docs = _load(path="scripts/docs.py")


@cache
def _facts(*, category: str) -> list[Facts]:
    return category_facts(category=category, root=ROOT)


def _prose(*, text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.S)


@pytest.mark.parametrize("category", list(catalog()))
def test_every_component_has_a_page_and_one_index_row(category: str) -> None:
    facts = _facts(category=category)
    index = pages.index_text(category=category, facts=facts)
    rows = re.findall(r"^\| \[(\w+)\]\(\1\.md\) \|", index, re.M)
    assert sorted(rows) == sorted(names(category=category))
    table = [line for line in index.splitlines() if line.startswith("|")]
    assert len({len(re.findall(r"(?<!\\)\|", line)) for line in table}) == 1
    assert category in pages.ABOUT
    for item in facts:
        text = pages.page_text(facts=item)
        assert text.startswith(f"# {item.name}\n\n{item.summary}\n")
        assert VERSION_LABEL.search(_prose(text=text)) is None, item.name
        # A section heading is always followed by content.
        assert re.search(r"^## [^\n]+\n+(?=## |\Z)", text, re.M) is None, item.name


def test_version_labels_are_caught() -> None:
    for text in ("Added in v0.9", "since v1", "new in KairoTS 2"):
        assert VERSION_LABEL.search(text)


@pytest.mark.parametrize(
    ("category", "name"),
    [
        ("models", "DLinear"),
        ("models", "Transformer"),
        ("strategies", "FjORD"),
        ("data/sources", "ETDataset"),
        ("schedulers", "Exponential"),
    ],
)
def test_page_settings_equal_kairots_show(
    category: str, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from kairots.__main__ import _show

    _show(arguments=[category, name])
    shown = re.findall(r"^(\w+): ", capsys.readouterr().out, re.M)
    text = pages.page_text(
        facts=component_facts(category=category, name=name, root=ROOT)
    )
    table = text.split("## Settings\n")[1].split("\n## ")[0]
    rows = re.findall(r"^\| `(\w+)` \|", table, re.M)
    assert sorted(rows) == sorted(shown)


def test_catalogue_and_pages_agree() -> None:
    catalogue = _load(path="scripts/catalogue.py")
    data = catalogue.build()
    kinds = {kind: category for kind, _, category in catalogue.KINDS}
    initials = {kind: initial for kind, initial, _ in catalogue.KINDS}
    facts = {
        (category, item.name): item
        for category in kinds.values()
        for item in _facts(category=category)
    }
    for row in data["ALL"]:
        category, name = kinds[row["kind"]], row["name"]
        item = facts[category, name]
        assert row["configs"] == len(item.configs), name
        assert row["about"] == item.summary, name
        fields = {setting.field for setting in settings(component=get(category=category, name=name))}  # fmt: skip
        assert set(row["knobs"]) <= fields, name
        page = data["LK"][f"{initials[row['kind']]}:{name}"]["page"]
        assert page == f"../reference/components/{category}/{name}.html"


def test_works_with_follows_the_loader() -> None:
    from kairots.config.schema import Experiment

    dlinear = component_facts(category="models", name="DLinear", root=ROOT)
    partners = pages.partners(facts=dlinear, category="strategies")
    assert "FedAvg" in partners
    assert "HeteroFL" not in partners and "SplitNN" not in partners
    for strategy, constants in catalog()["strategies"].items():
        if "MODELS" not in constants:
            continue
        excluded = next(
            name
            for name in names(category="models")
            if compatible(model=name, strategy=strategy) is not None
        )
        facts = component_facts(category="strategies", name=strategy, root=ROOT)
        assert excluded not in pages.partners(facts=facts, category="models")
        with pytest.raises(ValueError):
            Experiment.from_dict(
                values={"model": {"name": excluded}, "strategy": {"name": strategy}}
            )


def test_every_usage_command_loads() -> None:
    from kairots.__main__ import experiments

    for category in ("models", "strategies", "tasks", "schedulers", "augmentations"):
        for item in _facts(category=category):
            command = pages.usage(facts=item)
            if command is None:
                continue
            _, _, _, _, path, *override = command.split()
            assert experiments(path=str(ROOT / path), arguments=override), item.name


def test_complexity_fields_use_the_agreed_notation() -> None:
    for category in ("models", "strategies", "data/sources"):
        for item in _facts(category=category):
            found = complexity_errors(
                fields=dict(item.header), model=category == "models"
            )
            assert found == [], item.name


@pytest.mark.parametrize(
    ("fields", "model"),
    [
        ({"Time complexity": "O(L^2)"}, True),
        ({"Memory complexity": "L"}, True),
        ({"Time complexity": "L"}, False),
        ({"Time complexity": "about linear"}, True),
    ],
)
def test_bad_complexity_fields_are_caught(fields: dict[str, str], model: bool) -> None:
    assert complexity_errors(fields=fields, model=model)


def test_broken_internal_links_are_caught(tmp_path: Path) -> None:
    (tmp_path / "a.html").write_text(
        '<a href="b.html#here"></a><a href="https://example.com"></a>', encoding="utf-8"
    )
    (tmp_path / "b.html").write_text('<p id="here"></p>', encoding="utf-8")
    assert docs.broken_links(root=tmp_path) == []
    (tmp_path / "a.html").write_text(
        '<a href="b.html#gone"></a><a href="c.html"></a>', encoding="utf-8"
    )
    assert len(docs.broken_links(root=tmp_path)) == 2
