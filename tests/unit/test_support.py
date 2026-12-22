"""The support charts cover every category and family and stay valid Mermaid flowcharts."""

import re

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
            assert not group or f'["{group} ({size})"]' in page, (category, group)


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
    from pathlib import Path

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
