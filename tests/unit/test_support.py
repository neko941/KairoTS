"""The support charts cover every category and family and stay valid Mermaid flowcharts."""

import re
from pathlib import Path

from kairots import _support
from kairots._catalog import group_names, groups
from kairots.registry import catalog

_LINE = re.compile(r'^    ([A-Za-z0-9_]+)(\["[^"\[\]]*"\]| --> [A-Za-z0-9_]+)$')


def test_every_category_is_charted() -> None:
    overview = _support.overview()
    for category, components in catalog().items():
        assert f'["{category} ({len(components)})"]' in overview, category


def test_every_family_is_named_with_its_size() -> None:
    page = _support.markdown()
    for category, components in catalog().items():
        for group in groups(components=components):
            size = sum(group in group_names(constants=c) for c in components.values())
            title = group.rpartition(" > ")[2]
            assert not group or f'["{title} ({size})"]' in page, (category, group)


def test_charts_are_plain_flowcharts() -> None:
    charts = [_support.overview()] + [
        _support.section_chart(title=title) for title, _ in _support.SECTIONS
    ]
    for chart in charts:
        first, *lines = chart.splitlines()
        assert first == "flowchart LR"
        for line in lines:
            assert _LINE.match(line), line


def test_round_chart_names_real_steps() -> None:
    """The round chart in the strategies guide names only steps the orchestrator calls."""
    root = Path(__file__).parents[2]
    guide = (root / "docs" / "customization" / "strategies.md").read_text(
        encoding="utf-8"
    )
    loop = (root / "src" / "kairots" / "runtime" / "orchestrator.py").read_text(
        encoding="utf-8"
    )
    chart = (
        guide.split("## One round", 1)[1].split("```mermaid", 1)[1].split("```", 1)[0]
    )
    for step in re.findall(r"strategy\.(\w+)", chart):
        assert f"strategy.{step}(" in loop, step


def test_metric_families_nest_and_match_their_headers() -> None:
    chart = "\n".join(_support._category(category="metrics"))
    assert "    metrics --> metrics_Point_forecast\n" in chart
    assert "metrics_Point_forecast --> metrics_Point_forecast___Scaled" in chart
    for name, constants in catalog()["metrics"].items():
        family = constants.get("GROUP")
        assert family, name
        path = Path(_support.__file__).parent / "metrics" / f"{name}.py"
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("Family: "):
                assert line == f"Family: {family}", name


def test_model_headers_name_the_same_families_as_the_code() -> None:
    for name, constants in catalog()["models"].items():
        path = Path(_support.__file__).parent / "models" / f"{name}.py"
        listed = ", ".join(
            f"Model > {group}" for group in group_names(constants=constants)
        )
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("Family: "):
                assert line == f"Family: {listed}", name


def test_branches_stay_beside_their_family() -> None:
    order = groups(components=catalog()["models"])
    families = [group.split(" > ")[0] for group in order]
    changes = sum(a != b for a, b in zip(families, families[1:], strict=False))
    assert changes == len(set(families)) - 1
