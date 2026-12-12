"""README coverage table: each category's component count and families, linked to the hosted docs.

`python -m kairots catalog` rewrites it from the registry; `--check` fails when it is stale.
Families are a category's abstract base classes when it has them (strategies), else its `GROUP` values.
A `GROUP` is one name, or a tuple of names for a component that combines several families.
A category with neither leaves the cell empty."""

import re
from collections import Counter
from pathlib import Path

from kairots.registry import catalog

ROOT = Path(__file__).parents[2]
README = ROOT / "README.md"
DOCS = "https://neko941.github.io/KairoTS/reference/components"
START, END = "<!-- catalog:start -->", "<!-- catalog:end -->"


def group_names(*, constants: dict) -> tuple[str, ...]:
    """A component's groups: its `GROUP` name, each name of a `GROUP` tuple, or ("",) without one."""
    group = constants.get("GROUP", "")
    return tuple(group) if isinstance(group, tuple) else (group,)


def groups(*, components: dict[str, dict]) -> list[str]:
    """Largest group first, ties by name; "" collects components without a GROUP."""
    counts = Counter(
        group
        for constants in components.values()
        for group in group_names(constants=constants)
    )
    return sorted(counts, key=lambda group: (-counts[group], group))


def families(*, category: str) -> list[str]:
    """Abstract family classes of a category with a family tree: `ABSTRACT = True` modules beside `base.py`."""
    if category != "strategies":
        return []
    directory = Path(__file__).parent / category
    return sorted(
        path.stem
        for path in directory.glob("*.py")
        if path.stem != "base"
        and re.search(r"^    ABSTRACT = True$", path.read_text(encoding="utf-8"), re.M)
    )


def _coverage() -> str:
    lines = [START, "", "| Category | Count | Families |", "|---|---|---|"]
    for category, components in catalog().items():
        named = families(category=category) or [
            group for group in groups(components=components) if group
        ]
        covers = ", ".join(named)
        page = f"{DOCS}/{category}/index.html"
        lines.append(f"| [`{category}`]({page}) | {len(components)} | {covers} |")
    return "\n".join([*lines, "", END])


def write(*, check: bool) -> bool:
    """Rewrite (or, with `check`, compare) the README table; return whether it was stale."""
    readme = README.read_text(encoding="utf-8")
    head, rest = readme.split(START, 1)
    wanted = head + _coverage() + rest.split(END, 1)[1]
    stale = wanted != readme
    if stale and not check:
        README.write_text(wanted, encoding="utf-8", newline="\n")
    return stale
