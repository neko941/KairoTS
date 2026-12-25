"""Sphinx configuration; `python scripts/docs.py` builds with warnings as errors."""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _pages import write_pages  # noqa: E402

from kairots import __version__  # noqa: E402
from kairots._support import markdown  # noqa: E402
from kairots.config.json_schema import build as config_schema  # noqa: E402

project = "KairoTS"
release = __version__
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinxcontrib.mermaid",
    "sphinx_copybutton",
]
copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True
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


write_pages()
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
