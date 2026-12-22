"""Sphinx configuration; `python scripts/docs.py` builds with warnings as errors."""

import importlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

from kairots import __version__
from kairots._catalog import group_names, groups
from kairots._docs import header
from kairots._support import markdown
from kairots.config.json_schema import build as config_schema
from kairots.limits import limits
from kairots.registry import catalog, get, module

project = "KairoTS"
release = __version__
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinxcontrib.mermaid",
]
myst_fence_as_directive = ["mermaid"]
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build", "_categories.md", "_extra", "catalogue"]
# The catalogue page (scripts/catalogue.py) is copied to catalogue/index.html as is.
html_extra_path = ["_extra"]
html_theme = "pydata_sphinx_theme"
html_title = "KairoTS"
html_static_path = ["_static"]
html_css_files = ["kairots.css"]
# Description and link preview for every page (the image is the catalogue's preview).
myst_html_meta = {
    "description": "KairoTS: a modular framework for time-series learning: centralized, federated, continual and online.",
    "property=og:image": "https://neko941.github.io/KairoTS/catalogue/preview.png",
    "name=twitter:card": "summary_large_image",
}
autodoc_typehints = "description"
autodoc_member_order = "bysource"
napoleon_google_docstring = True
napoleon_numpy_docstring = False
myst_heading_anchors = 3

REFERENCE = Path(__file__).parent / "reference"


def _write_component(*, category: str, name: str, constants: dict[str, object]) -> str:
    """One page per component: docstring, declared constants, Config, members."""
    dotted = module(category=category, name=name)
    page = Path("components") / category / f"{name}.md"
    lines = [
        f"# {name}",
        "",
        f"Category `{category}`, module `{dotted}`.",
        f'Select it with `"name": "{name}"`.',
        "",
    ]
    # The paper header and extra fields (contributing.md, Paper header), as the catalogue page shows them.
    fields = header(docstring=inspect.getdoc(importlib.import_module(dotted)) or "")
    fields = [(key, value) for key, value in fields if value != "none"]
    if fields:
        lines += ["| Field | Value |", "|---|---|"]
        lines += [f"| {key} | {value.replace('|', '/')} |" for key, value in fields]
        lines.append("")
    if constants:
        lines += ["| Constant | Value |", "|---|---|"]
        lines += [
            f"| `{key}` | `{value}` |" for key, value in sorted(constants.items())
        ]
        lines.append("")
    # Declared field limits (kairots.limits); a config outside them fails when it loads.
    config_type = getattr(get(category=category, name=name), "Config", None)
    limited = limits(config_type) if config_type is not None else ()
    if limited:
        lines += ["| Field | Allowed values |", "|---|---|"]
        for field, declared in limited:
            allowed = "; ".join(str(limit) for limit in declared).replace("|", "/")
            lines.append(f"| `{field}` | {allowed} |")
        lines.append("")
    lines += [
        "```{eval-rst}",
        f".. automodule:: {dotted}",
        "",
        f".. autoclass:: {dotted}.{name}",
        "   :members:",
        "   :exclude-members: Config",
        "",
        f".. autoclass:: {dotted}.{name}.Config",
        "```",
        "",
    ]
    target = REFERENCE / page
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return page.as_posix()


def _write_catalog() -> None:
    """Regenerate the registry overview, category tables, and component pages."""
    # Component pages are generated; remove pages of deleted or moved components.
    for path in (REFERENCE / "components").rglob("*.md"):
        path.unlink()
    lines = [
        "# Component catalog",
        "",
        "Every selectable component has a category.",
        "Each category opens a table of its components.",
        "Each component name opens its page with its constants and Config.",
        "Generated from the registry on every build.",
        "`python -m kairots list` prints the same list.",
        "Constants are explained in [Where a component can be used](../customization/index.md#where-a-component-can-be-used).",
        "",
        "| Category | Components |",
        "|---|---|",
    ]
    indexes: list[str] = []
    front = ["| Category | Components | Groups |", "|---|---|---|"]
    for category, components in catalog().items():
        rows = [f"# `{category}`", ""]
        pages: list[str] = []
        for group in groups(components=components):
            if group:
                rows += [f"## {group}", ""]
            rows += ["| Name | Summary | Uses |", "|---|---|---|"]
            for name, constants in components.items():
                if group not in group_names(constants=constants):
                    continue
                page = _write_component(
                    category=category, name=name, constants=constants
                )
                if Path(page).name not in pages:
                    pages.append(Path(page).name)
                doc = inspect.getdoc(
                    importlib.import_module(module(category=category, name=name))
                )
                summary = (doc or "").split("\n\n")[0].replace("\n", " ")
                tasks = constants.get("TASKS")
                details = (
                    ", ".join(f"`{task}`" for task in tasks) if tasks else "any task"
                )
                if category == "strategies":
                    # A method's families are its abstract parents.
                    details = "families: " + ", ".join(
                        f"`{family.__name__}`"
                        for family in get(category=category, name=name).__mro__[1:-2]
                        if family.__dict__.get("ABSTRACT")
                    )
                rows.append(
                    f"| [{name}]({Path(page).name}) | "
                    f"{summary.replace('|', '/') or '-'} | {details} |"
                )
            rows.append("")
        rows += ["", "```{toctree}", ":hidden:", "", *pages, "```", ""]
        index = f"components/{category}/index.md"
        (REFERENCE / index).write_text("\n".join(rows), encoding="utf-8")
        indexes.append(index)
        lines.append(f"| [`{category}`]({index}) | {len(components)} |")
        named = ", ".join(group for group in groups(components=components) if group)
        front.append(
            f"| [`{category}`](reference/{index}) | {len(components)} | {named or '-'} |"
        )
    (REFERENCE / "catalog.md").write_text("\n".join([*lines, ""]), encoding="utf-8")
    # The front page includes this table and puts every category in the navigation bar.
    toctree = ["```{toctree}", ":caption: Components", ":hidden:", ""]
    toctree += [f"reference/{index}" for index in indexes]
    (REFERENCE.parent / "_categories.md").write_text(
        "\n".join([*front, "", *toctree, "```", ""]), encoding="utf-8"
    )


def _write_reproductions() -> None:
    """List every config that declares the published setting it reproduces."""
    configs = Path(__file__).parents[1] / "configs"
    lines = [
        "# Paper settings covered",
        "",
        "The `reproduces` block identifies a published setting.",
        "Configs without that block are examples.",
        "",
        "| Config | Sweep | Paper | Code |",
        "|---|---|---|---|",
    ]
    for path in sorted(configs.rglob("*.json")):
        values = json.loads(path.read_text(encoding="utf-8"))
        block = values.get("reproduces")
        if block is None:
            continue
        name = path.relative_to(configs).as_posix()
        axes = values.get("sweep", {})
        sweep = " × ".join(
            ", ".join(
                f"{field.split('.')[-1]} {'/'.join(map(str, column))}"
                for field, column in axis.items()
            )
            for axis in (axes if isinstance(axes, list) else [axes])
            if axis
        )
        lines.append(
            f"| `{name}` | {sweep or '-'} | {block['paper']} "
            f"| {block.get('code') or '-'} |"
        )
    lines.append("")
    (REFERENCE / "reproductions.md").write_text("\n".join(lines), encoding="utf-8")


def _write_support() -> None:
    """Chart every category by its groups or families (kairots._support)."""
    (REFERENCE / "support.md").write_text(markdown(), encoding="utf-8")


_write_catalog()
_write_reproductions()
_write_support()


def _write_catalogue_page() -> None:
    """Build the catalogue page from the docstrings into _extra, which Sphinx copies to the site."""
    root = Path(__file__).parents[1]
    target = Path(__file__).parent / "_extra" / "catalogue" / "index.html"
    subprocess.run(
        [sys.executable, str(root / "scripts" / "catalogue.py"), "--out", str(target)],
        check=True,
    )


_write_catalogue_page()


def _write_config_schema() -> None:
    """Publish the config JSON Schema at the site root, where `$schema` can point."""
    target = Path(__file__).parent / "_extra" / "kairots.schema.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(config_schema(), separators=(",", ":"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


_write_config_schema()
