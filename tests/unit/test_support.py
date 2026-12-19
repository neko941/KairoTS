"""The support charts cover every registered component and stay valid Mermaid flowcharts."""

import re

from kairots import _support
from kairots._catalog import group_names
from kairots.registry import catalog

_LINE = re.compile(r'^    ([A-Za-z0-9_]+)(\["[^"\[\]]*"\]| --> [A-Za-z0-9_]+)$')


def test_every_category_is_charted() -> None:
    overview = _support.overview()
    for category, components in catalog().items():
        assert f'["{category} ({len(components)})"]' in overview, category


def test_every_component_or_group_is_named() -> None:
    page = _support.markdown()
    for category, components in catalog().items():
        for name, constants in components.items():
            groups = [group for group in group_names(constants=constants) if group]
            # A large group or flat category shows a count instead of names.
            assert name in page or groups or len(components) > _support.LISTED, name
            for group in groups:
                assert f"<b>{group} (" in page, (category, group)


def test_charts_are_plain_flowcharts() -> None:
    charts = [_support.overview()] + [
        _support.section_chart(title=title) for title, _ in _support.SECTIONS
    ]
    for chart in charts:
        first, *lines = chart.splitlines()
        assert first == "flowchart LR"
        for line in lines:
            assert _LINE.match(line), line


def test_continual_family_sits_under_offline() -> None:
    chart = _support.section_chart(title="How it learns")
    assert "training_Offline --> training_Continual" in chart
    assert "training_Continual --> training_ClassIncremental" in chart
    assert "learners_Gradient --> learners_Reinforce" in chart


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
