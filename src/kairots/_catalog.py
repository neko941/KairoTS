"""README coverage table: each category's component count and groups, linked to the hosted docs.

`python -m kairots catalog` rewrites it from the registry; `--check` fails when it is stale.
A component's `GROUP` constant names its group; the docs build uses the same grouping."""

from collections import Counter
from pathlib import Path

from kairots.registry import catalog

ROOT = Path(__file__).parents[2]
README = ROOT / "README.md"
DOCS = "https://neko941.github.io/KairoTS/reference/components"
START, END = "<!-- catalog:start -->", "<!-- catalog:end -->"


def groups(*, components: dict[str, dict]) -> list[str]:
    """Largest group first, ties by name; "" collects components without a GROUP."""
    counts = Counter(constants.get("GROUP", "") for constants in components.values())
    return sorted(counts, key=lambda group: (-counts[group], group))


def _coverage() -> str:
    lines = [START, "", "| Category | Count | Covers |", "|---|---|---|"]
    for category, components in catalog().items():
        named = [group for group in groups(components=components) if group]
        covers = (
            ", ".join(named)
            if named
            else ", ".join(components)
            if len(components) <= 16
            else "-"
        )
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
