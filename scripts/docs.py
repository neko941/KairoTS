"""Build the HTML docs into docs/_build/html, failing on any warning or broken internal link.

Usage: python scripts/docs.py [--links].
`--links` checks the built pages only, without building them again."""

import re
import subprocess
import sys
from html import unescape
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).parents[1]
HTML = ROOT / "docs" / "_build" / "html"


def broken_links(*, root: Path) -> list[str]:
    """Links and images of built pages whose file or anchor is missing under `root`."""
    texts = {
        path.resolve(): path.read_text(encoding="utf-8")
        for path in root.rglob("*.html")
        if "_static" not in path.relative_to(root).parts
    }
    anchors = {
        path: set(re.findall(r'\sid="([^"]+)"', text)) for path, text in texts.items()
    }
    errors = []
    for path, text in texts.items():
        # The catalogue draws its rows with a script, so its links sit in its data.
        found = set(re.findall(r'\s(?:href|src)="([^"]+)"', text))
        if path.parent.name == "catalogue":
            found = set(re.findall(r'"page": "([^"]+)"', text))
        for link in sorted(found):
            parts = urlsplit(unescape(link))
            if parts.scheme or parts.netloc:
                continue
            target = (
                (path.parent / unquote(parts.path)).resolve() if parts.path else path
            )
            name = path.relative_to(root.resolve()).as_posix()
            if not target.exists():
                errors.append(f"{name}: {link} is missing")
            elif (
                parts.fragment
                and target in anchors
                and target.parent.name != "catalogue"
                and unquote(parts.fragment) not in anchors[target]
            ):
                errors.append(f"{name}: {link} has no such anchor")
    return errors


def main() -> int:
    if "--links" not in sys.argv[1:]:
        code = subprocess.call(
            [sys.executable, "-m", "sphinx", "-W", "--keep-going", "-q", "-b", "html"]
            + [str(ROOT / "docs"), str(HTML)]
        )
        if code:
            return code
    errors = broken_links(root=HTML)
    if errors:
        print("\n".join(errors), file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
