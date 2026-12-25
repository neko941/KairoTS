import re
from pathlib import Path

import pytest

from kairots._docs import check_markdown, check_python, header

ROOT = Path(__file__).parents[2]


def test_markdown_checker_rejects_multiple_sentences_on_one_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "page.md"
    path.write_text("# Page\n\nFirst sentence. Second sentence.\n", encoding="utf-8")

    assert any("one sentence per line" in error for error in check_markdown(path=path))


def test_markdown_checker_checks_list_item_sentences_and_continuations(
    tmp_path: Path,
) -> None:
    path = tmp_path / "page.md"
    path.write_text(
        "- First sentence. Second sentence.\n  Third sentence.\n", encoding="utf-8"
    )

    assert (
        sum("one sentence per line" in error for error in check_markdown(path=path))
        == 1
    )


def test_markdown_checker_rejects_wrapped_sentence(tmp_path: Path) -> None:
    path = tmp_path / "page.md"
    path.write_text("A sentence that continues\non the next line.\n", encoding="utf-8")

    assert any(
        "must end before the next line" in error for error in check_markdown(path=path)
    )


def test_markdown_checker_rejects_unclosed_bold(tmp_path: Path) -> None:
    path = tmp_path / "page.md"
    path.write_text(
        "- **Open.\n- **Closed.**\n  More text.\n- `2**bits` levels.\n",
        encoding="utf-8",
    )

    assert check_markdown(path=path) == [
        f"{path}:1: close bold text on the line that opens it"
    ]


def test_python_checker_rejects_wrapped_docstring_sentence(tmp_path: Path) -> None:
    path = tmp_path / "example.py"
    path.write_text(
        '"""Summary.\n\nA sentence that continues\non the next line.\n"""\n',
        encoding="utf-8",
    )

    assert any(
        "must end before the next line" in error for error in check_python(path=path)
    )


def test_python_checker_checks_docstring_list_items(tmp_path: Path) -> None:
    path = tmp_path / "example.py"
    path.write_text(
        '"""Summary.\n\n- First sentence. Second sentence.\n"""\n', encoding="utf-8"
    )

    assert any("one sentence per line" in error for error in check_python(path=path))


def test_python_checker_rejects_prose_over_160_columns(tmp_path: Path) -> None:
    path = tmp_path / "example.py"
    sentence = "A very long sentence " + "with detail " * 20 + "ends here."
    path.write_text(f'"""{sentence}"""\n', encoding="utf-8")

    assert any("exceeds 160 columns" in error for error in check_python(path=path))


def test_markdown_checker_rejects_prose_over_160_columns(tmp_path: Path) -> None:
    path = tmp_path / "page.md"
    path.write_text(
        "A very long sentence " + "with detail " * 20 + "ends here.\n", encoding="utf-8"
    )

    assert any("exceeds 160 columns" in error for error in check_markdown(path=path))


def test_markdown_checker_exempts_urls_and_tables(tmp_path: Path) -> None:
    path = tmp_path / "page.md"
    path.write_text(
        "| " + "cell " * 40 + "|\n"
        "A citation https://example.com/" + "long" * 50 + " ends here.\n",
        encoding="utf-8",
    )

    assert check_markdown(path=path) == []


def test_markdown_checker_accepts_structured_lines_and_abbreviations(
    tmp_path: Path,
) -> None:
    path = tmp_path / "page.md"
    path.write_text(
        "A sentence with e.g. an abbreviation continues on this line.\n\n"
        "- A list item\n"
        "| a table row |\n\n"
        ".. rubric:: A rubric\n\n"
        "```text\nA code line\n```\n",
        encoding="utf-8",
    )

    assert check_markdown(path=path) == []


def test_python_checker_requires_a_module_summary_and_blank_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "example.py"
    path.write_text('"""Summary.\nDetails.\n"""\n', encoding="utf-8")

    assert any("blank line" in error for error in check_python(path=path))


def test_python_checker_requires_pinned_paper_code(tmp_path: Path) -> None:
    path = tmp_path / "example.py"
    commit = "a" * 40
    source = (
        '"""Summary.\n\n'
        "Title: Example paper\n"
        "Authors: Example\n"
        "Venue: preprint\n"
        "DOI: none\n"
        "Preprint: none\n"
        f"Code: https://example.org/team/one/tree/{commit}\n"
        f"Code: https://example.org/team/two/tree/{commit}\n"
        "ID: none\n"
        "Family: Example\n"
        'Tasks: Classification\n"""\n'
    )
    path.write_text(source, encoding="utf-8")
    assert check_python(path=path) == []

    path.write_text(source.replace(commit, "main"), encoding="utf-8")
    assert any("pinned commit" in error for error in check_python(path=path))

    path.write_text('"""Example cites arXiv:2403.14587v2."""\n', encoding="utf-8")
    assert any("module paper header" in error for error in check_python(path=path))


def test_python_checker_orders_extra_header_fields(tmp_path: Path) -> None:
    path = tmp_path / "example.py"
    source = '"""Summary.\n\nTitle: none\nTime complexity: L\nTest steps: 1\n"""\n'
    path.write_text(source, encoding="utf-8")
    assert check_python(path=path) == []
    assert header(docstring=source.strip('"\n')) == [
        ("Title", "none"),
        ("Time complexity", "L"),
        ("Test steps", "1"),
    ]

    path.write_text(source.replace("Title: none\n", ""), encoding="utf-8")
    assert check_python(path=path) == []

    swapped = source.replace(
        "Time complexity: L\nTest steps: 1", "Test steps: 1\nTime complexity: L"
    )
    path.write_text(swapped, encoding="utf-8")
    assert any("extra header fields" in error for error in check_python(path=path))


def test_python_checker_orders_metric_review_fields(tmp_path: Path) -> None:
    path = tmp_path / "metric.py"
    source = (
        '"""Summary.\n\nError type: Scaled\nOptimal for: Median\nError source: x\n"""\n'
    )
    path.write_text(source, encoding="utf-8")
    assert check_python(path=path) == []
    swapped = source.replace(
        "Error type: Scaled\nOptimal for: Median",
        "Optimal for: Median\nError type: Scaled",
    )
    path.write_text(swapped, encoding="utf-8")
    assert any("extra header fields" in error for error in check_python(path=path))


def test_group_names_reads_one_group_or_a_tuple() -> None:
    from kairots._catalog import group_names, groups

    assert group_names(constants={"GROUP": "Linear"}) == ("Linear",)
    assert group_names(constants={"GROUP": ("Convolutional", "Recurrent")}) == (
        "Convolutional",
        "Recurrent",
    )
    assert group_names(constants={}) == ("",)
    components = {"A": {"GROUP": ("X", "Y")}, "B": {"GROUP": "X"}}
    assert groups(components=components) == ["X", "Y"]


def test_charts_name_families_not_components() -> None:
    from kairots._catalog import groups
    from kairots._support import markdown
    from kairots.registry import catalog

    pages = [ROOT / "README.md", *(ROOT / "docs" / "customization").glob("*.md")]
    text = "\n".join(
        [markdown(), *(page.read_text(encoding="utf-8") for page in pages)]
    )
    charts = "\n".join(re.findall(r"```mermaid\n(.*?)```", text, re.S))
    named = {name for components in catalog().values() for name in components}
    families = {
        word
        for components in catalog().values()
        for group in groups(components=components)
        for word in re.findall(r"\w+", group)
    }
    assert set(re.findall(r"\w+", charts)) & named <= families


@pytest.mark.parametrize(
    "category", ["augmentations", "evaluation", "learners", "training"]
)
def test_a_guide_page_charts_every_family(category: str) -> None:
    from kairots._catalog import groups
    from kairots.registry import catalog

    page = ROOT / "docs" / "customization" / f"{category}.md"
    charts = "".join(
        re.findall(r"```mermaid\n(.*?)```", page.read_text(encoding="utf-8"), re.S)
    )
    families = groups(components=catalog()[category])
    assert [family for family in families if f'["{family}' not in charts] == []


@pytest.mark.parametrize(
    "category",
    ["data/sources", "evaluation", "models", "strategies", "tasks", "training"],
)
def test_the_readme_table_names_every_family(category: str) -> None:
    from kairots._catalog import groups
    from kairots.registry import catalog

    row = {"data/sources": "Data", "models": "Model", "strategies": "Strategy"}.get(
        category, category.removesuffix("s").capitalize()
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    families = re.search(rf"^\| \*\*{row}\*\* \| (.*?) \|$", readme, re.M)
    assert families is not None
    assert set(families[1].split(", ")) == {
        group.split(" > ")[0] for group in groups(components=catalog()[category])
    } - {""}
