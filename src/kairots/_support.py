"""Mermaid charts of everything KairoTS supports, built from the registry for the documentation build.

A chart stops at families, the components' `GROUP` values, so it stays readable as components are added.
A category without them is one box.
The component catalog lists the components."""

from kairots._catalog import group_names, groups
from kairots.registry import catalog

# Sections of the overview, in reading order; a category missing here goes to "Other".
SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "How it learns",
        (
            "strategies",
            "training",
            "learners",
            "replay",
            "adaptation",
            "environments",
            "topologies",
            "initializers",
            "optimizers",
            "schedulers",
        ),
    ),
    ("What it learns", ("tasks", "models")),
    (
        "Data",
        (
            "data/sources",
            "data/combined",
            "data/partitions",
            "data/splits",
            "data/views",
            "data/stores",
            "augmentations",
            "scalers",
        ),
    ),
    ("How it is scored and run", ("evaluation", "metrics", "runtime/executors")),
)


def _identifier(*parts: str) -> str:
    """A Mermaid node id: letters, digits and underscores only."""
    return "_".join("".join(c if c.isalnum() else "_" for c in part) for part in parts)


def _category(*, category: str) -> list[str]:
    """Chart lines for one category: its node, then one node per family."""
    components = catalog()[category]
    root = _identifier(category)
    lines = [f'    {root}["<b>{category} ({len(components)})</b>"]']
    # A family inside another, such as "Point forecast > Scaled", hangs below it.
    branches = dict.fromkeys(
        " > ".join(group.split(" > ")[:depth])
        for group in groups(components=components)
        if group
        for depth in range(1, group.count(" > ") + 2)
    )
    for branch in branches:
        size = sum(
            any(
                name == branch or name.startswith(f"{branch} > ")
                for name in group_names(constants=constants)
            )
            for constants in components.values()
        )
        parent, _, title = branch.rpartition(" > ")
        child = _identifier(category, branch)
        lines += [
            f'    {child}["{title} ({size})"]',
            f"    {_identifier(category, parent) if parent else root} --> {child}",
        ]
    return lines


def sections() -> list[tuple[str, list[str]]]:
    """Each section title with its categories; unlisted categories go to "Other"."""
    known = set(catalog())
    listed = [
        (title, [category for category in categories if category in known])
        for title, categories in SECTIONS
    ]
    named = {category for _, categories in listed for category in categories}
    other = sorted(known - named)
    return listed + ([("Other", other)] if other else [])


def overview() -> str:
    """The overview chart: every category with its component count, by section."""
    lines = ["flowchart LR", '    kairots["<b>KairoTS</b>"]']
    for title, categories in sections():
        section = _identifier("section", title)
        lines.append(f'    {section}["<b>{title}</b>"]')
        lines.append(f"    kairots --> {section}")
        for category in categories:
            node = _identifier(category)
            lines.append(f'    {node}["{category} ({len(catalog()[category])})"]')
            lines.append(f"    {section} --> {node}")
    return "\n".join(lines)


def section_chart(*, title: str) -> str:
    """One section's chart: each category and its families."""
    categories = dict(sections())[title]
    lines = ["flowchart LR"]
    for category in categories:
        lines += _category(category=category)
    return "\n".join(lines)


def markdown() -> str:
    """The support page: the overview, then one chart per section."""
    parts = [
        "# What KairoTS supports",
        "",
        "Generated from the registry on every build, so every box is a category or family in the code.",
        "Numbers count components; the [component catalog](catalog.md) lists them by name.",
        "",
        "```mermaid",
        overview(),
        "```",
        "",
    ]
    for title, _ in sections():
        parts += [
            f"## {title}",
            "",
            "```mermaid",
            section_chart(title=title),
            "```",
            "",
        ]
    return "\n".join(parts)
