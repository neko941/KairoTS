"""Component families shared by the documentation build and the catalogue page.

Families are a category's abstract base classes when it has them (strategies), else its `GROUP` values.
A `GROUP` is one name, or a tuple of names for a component that combines several families.
A category with neither leaves the cell empty."""

import re
from collections import Counter
from pathlib import Path


def group_names(*, constants: dict) -> tuple[str, ...]:
    """A component's groups: its `GROUP` name, each name of a `GROUP` tuple, or ("",) without one."""
    group = constants.get("GROUP", "")
    return tuple(group) if isinstance(group, tuple) else (group,)


def groups(*, components: dict[str, dict]) -> list[str]:
    """Largest family first, then its largest branch, ties by name; "" collects components without a GROUP."""
    counts = Counter(
        group
        for constants in components.values()
        for group in group_names(constants=constants)
    )
    # A family's branches, such as "Recurrent > xLSTM", stay together.
    totals = Counter(
        family
        for constants in components.values()
        for family in {
            name.split(" > ")[0] for name in group_names(constants=constants)
        }
    )
    return sorted(
        counts,
        key=lambda group: (
            -totals[group.split(" > ")[0]],
            group.split(" > ")[0],
            -counts[group],
            group,
        ),
    )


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
