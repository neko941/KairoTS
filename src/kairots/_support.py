"""Mermaid charts of everything KairoTS supports, built from the registry for the documentation build.

Each category is classified the way its own code classifies it.
Components that declare `GROUP` are grouped by it.
Otherwise a component sits under the family class it extends, when that family is not the whole category's base.
A category with neither is one flat list.
A node lists its members' names up to `LISTED` of them, and counts them past that."""

from collections.abc import Iterable

from kairots._catalog import group_names
from kairots.registry import catalog, get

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
LISTED = 20
PER_LINE = 5


def _identifier(*parts: str) -> str:
    """A Mermaid node id: letters, digits and underscores only."""
    return "_".join("".join(c if c.isalnum() else "_" for c in part) for part in parts)


def _names(*, names: Iterable[str]) -> str:
    """Names joined `PER_LINE` to a line, or their count past `LISTED`."""
    listed = sorted(names, key=str.lower)
    if len(listed) > LISTED:
        return f"{len(listed)} components"
    lines = [
        ", ".join(listed[start : start + PER_LINE])
        for start in range(0, len(listed), PER_LINE)
    ]
    return "<br/>".join(lines)


def _node(*, identifier: str, title: str, names: Iterable[str] = ()) -> str:
    listed = _names(names=names)
    label = f"<b>{title}</b><br/>{listed}" if listed else f"<b>{title}</b>"
    return f'    {identifier}["{label}"]'


def _parents(*, category: str) -> dict[str, str | None]:
    """Each class's family within the category: the first public class it extends there.

    A class every component inherits is the category's base, not a family, and is left out."""
    package = "kairots." + category.replace("/", ".")
    classes = {name: get(category=category, name=name) for name in catalog()[category]}

    def candidates(cls: type) -> list[type]:
        return [
            base
            for base in cls.__mro__[1:]
            if base.__module__.startswith(package) and not base.__name__.startswith("_")
        ]

    shared = set.intersection(*(set(candidates(cls)) for cls in classes.values()))
    parents: dict[str, str | None] = {}
    pending = list(classes.values())
    while pending:
        cls = pending.pop()
        if cls.__name__ in parents:
            continue
        family = next((base for base in candidates(cls) if base not in shared), None)
        parents[cls.__name__] = None if family is None else family.__name__
        if family is not None:
            pending.append(family)
    return parents


def _category(*, category: str) -> list[str]:
    """Chart lines for one category, under a node named after it."""
    components = catalog()[category]
    root = _identifier(category)
    lines: list[str] = []
    grouped: dict[str, list[str]] = {}
    for name, constants in components.items():
        for group in group_names(constants=constants):
            grouped.setdefault(group, []).append(name)
    if set(grouped) != {""}:
        lines.append(_node(identifier=root, title=f"{category} ({len(components)})"))
        for group in sorted(grouped, key=lambda group: (-len(grouped[group]), group)):
            child = _identifier(category, group or "ungrouped")
            lines.append(
                _node(
                    identifier=child,
                    title=f"{group or 'ungrouped'} ({len(grouped[group])})",
                    names=grouped[group],
                )
            )
            lines.append(f"    {root} --> {child}")
        return lines
    parents = _parents(category=category)
    if not any(parents.values()):
        lines.append(
            _node(
                identifier=root,
                title=f"{category} ({len(components)})",
                names=components,
            )
        )
        return lines
    lines.append(_node(identifier=root, title=f"{category} ({len(components)})"))
    for name, family in sorted(parents.items()):
        child = _identifier(category, name)
        # A family that is not selectable itself reads in italics.
        title = name if name in components else f"<i>{name}</i>"
        lines.append(_node(identifier=child, title=title))
        parent = root if family is None else _identifier(category, family)
        lines.append(f"    {parent} --> {child}")
    return lines


def _sections() -> list[tuple[str, list[str]]]:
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
    for title, categories in _sections():
        section = _identifier("section", title)
        lines.append(f'    {section}["<b>{title}</b>"]')
        lines.append(f"    kairots --> {section}")
        for category in categories:
            node = _identifier(category)
            lines.append(f'    {node}["{category} ({len(catalog()[category])})"]')
            lines.append(f"    {section} --> {node}")
    return "\n".join(lines)


def section_chart(*, title: str) -> str:
    """One section's chart: each category's groups, families or components."""
    categories = dict(_sections())[title]
    lines = ["flowchart LR"]
    for category in categories:
        lines += _category(category=category)
    return "\n".join(lines)


def markdown() -> str:
    """The support page: the overview, then one chart per section."""
    parts = [
        "# What KairoTS supports",
        "",
        "Generated from the registry on every build, so every box is a component or family in the code.",
        "Groups come from each component's `GROUP`; families come from the class a component extends.",
        "A family in italics is a base class, not selectable itself.",
        "[Component catalog](catalog.md) links every name to its page.",
        "",
        "```mermaid",
        overview(),
        "```",
        "",
    ]
    for title, _ in _sections():
        parts += [
            f"## {title}",
            "",
            "```mermaid",
            section_chart(title=title),
            "```",
            "",
        ]
    return "\n".join(parts)
