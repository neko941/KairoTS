"""Check sentence and module-summary rules for repository documentation."""

from __future__ import annotations

import ast
import re
from pathlib import Path

_SECTIONS = ("What", "Source", "Config fields", "Notes")
_FENCE = re.compile(r"^\s*(```|~~~)")
_HEADING = re.compile(r"^#{1,6}\s")
_LIST_ITEM = re.compile(r"^(\s*)(?:[-+*]\s+|\d+[.)]\s+)(?:\[[ xX]\]\s+)?")
_STRUCTURE = re.compile(r"^(?:\||\.\. |<[^>]+>)")
_FIELD = re.compile(r"^:[^:]+:")
_LINK_REFERENCE = re.compile(r"^(?:\[[^\]]+\]:\s*\S|\.\.\s+\[[^\]]+\]:)")
_URL = re.compile(r"^(?:https?://|www\.)\S+$")
_IMAGE = re.compile(r"^\[?!\[[^\]]+\]\([^)]*\)\]?\([^)]*\)$")
_DOCTEST = re.compile(r"^(?:>>>|\.\.\.)\s")
_ABBREVIATIONS = re.compile(
    r"\b(?:e\.g|i\.e|et\s+al|vs|Figs?|Eqs?|eqs?|Sec|No|Dr|Mr|Mrs|Ms|Prof|St|etc)\."
)
_SENTENCE_END = re.compile(r"(?<!\d)[.!?](?:[\"'’”\)\]]*)\s+(?=[A-Z0-9`\"'“‘])")
_URL_IN_LINE = re.compile(r"https?://\S+|www\.\S+")


def _sentences(*, line: str) -> int:
    prose = re.sub(r"`[^`]*`", "", line)
    prose = re.sub(r"https?://\S+", "", prose)
    prose = _ABBREVIATIONS.sub(
        lambda match: match.group().replace(".", "\ue000"), prose
    )
    return 1 + len(_SENTENCE_END.findall(prose))


def _sentence_ended(*, line: str) -> bool:
    ending = line.rstrip()
    while ending and ending[-1] in "\"'’”)]}`":
        ending = ending[:-1]
    return bool(ending and ending[-1] in ".?!:")


def _exempt(*, line: str, in_code: bool) -> bool:
    stripped = line.strip()
    return (
        in_code
        or not stripped
        or line.startswith(("    ", "\t"))
        or _FENCE.match(line) is not None
        or _HEADING.match(stripped) is not None
        or _STRUCTURE.match(stripped) is not None
        or _FIELD.match(stripped) is not None
        or _LINK_REFERENCE.match(stripped) is not None
        or _URL.fullmatch(stripped) is not None
        or _IMAGE.fullmatch(stripped) is not None
        or _DOCTEST.match(stripped) is not None
        or stripped.startswith("@")
        or stripped.startswith("[![")
    )


def _prose_errors(*, lines: list[str], path: Path, first_line: int = 1) -> list[str]:
    errors = []
    fenced = False
    bibtex_depth = 0
    doctest = False
    list_indent: int | None = None
    prose_lines = []
    for line in lines:
        item = _LIST_ITEM.match(line)
        if item:
            list_indent = len(item.group(1))
            prose_lines.append(line[item.end() :])
        elif list_indent is not None and line.startswith(" " * (list_indent + 2)):
            indent = len(line) - len(line.lstrip())
            prose_lines.append(line[indent:] if indent < list_indent + 4 else line)
        else:
            list_indent = None
            prose_lines.append(line)
    for index, line in enumerate(lines):
        stripped = prose_lines[index].strip()
        number = first_line + index
        fence = _FENCE.match(line)
        if fence:
            fenced = not fenced
            continue
        if stripped.startswith("@") and re.match(r"@\w+\s*\{", stripped):
            bibtex_depth += stripped.count("{") - stripped.count("}")
            continue
        if bibtex_depth:
            bibtex_depth += line.count("{") - line.count("}")
            continue
        if _DOCTEST.match(stripped):
            doctest = True
            continue
        if doctest:
            if not stripped:
                doctest = False
            else:
                continue
        if _exempt(line=line, in_code=fenced):
            continue
        if len(_URL_IN_LINE.sub("", stripped)) > 160:
            errors.append(f"{path}:{number}: prose line exceeds 160 columns")
        if _sentences(line=stripped) > 1:
            errors.append(f"{path}:{number}: split prose into one sentence per line")
        next_line = prose_lines[index + 1] if index + 1 < len(lines) else ""
        next_original = lines[index + 1] if index + 1 < len(lines) else ""
        next_is_item = _LIST_ITEM.match(next_original) is not None
        if (
            next_line.strip()
            and not next_is_item
            and not _exempt(line=next_line, in_code=fenced)
        ):
            if not _sentence_ended(line=stripped):
                errors.append(
                    f"{path}:{number}: prose line must end before the next line"
                )
    return errors


def _section_order(*, lines: list[str], path: Path, first_line: int = 1) -> list[str]:
    found = []
    for number, line in enumerate(lines, start=first_line):
        heading = line.strip().lstrip("#").strip()
        if heading.startswith(".. rubric:: "):
            heading = heading.removeprefix(".. rubric:: ").strip()
        if heading in _SECTIONS:
            found.append((_SECTIONS.index(heading), number, heading))
    order = [index for index, _, _ in found]
    if found and order != sorted(order):
        return [
            f"{path}:{found[-1][1]}: sections must follow What, Source, "
            "Config fields, Notes"
        ]
    return []


def check_markdown(*, path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    errors = _prose_errors(lines=lines, path=path)
    errors.extend(_section_order(lines=lines, path=path))
    return errors


def check_python(*, path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    errors = []
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        docstring = ast.get_docstring(node, clean=True)
        if docstring is None:
            continue
        lines = docstring.splitlines()
        line_number = getattr(node, "lineno", 1)
        if isinstance(node, ast.Module) and lines:
            if not lines[0].strip():
                errors.append(
                    f"{path}:{line_number}: module summary must be the first line"
                )
            if len(lines) > 1 and not any(not line.strip() for line in lines[1:]):
                if _sentences(line=" ".join(lines)) > 1:
                    errors.append(
                        f"{path}:{line_number}: module summary must be followed "
                        "by a blank line"
                    )
        errors.extend(_prose_errors(lines=lines, path=path, first_line=line_number))
        errors.extend(_section_order(lines=lines, path=path, first_line=line_number))
    return errors


def check_docs(*, root: Path | None = None) -> list[str]:
    root = root or Path(__file__).parents[2]
    paths = [
        root / "README.md",
        *sorted(
            path
            for path in (root / "docs").rglob("*.md")
            if "_build" not in path.relative_to(root / "docs").parts
        ),
        *sorted((root / "configs").rglob("README*.md")),
    ]
    markdown_errors = [
        error for path in paths if path.is_file() for error in check_markdown(path=path)
    ]
    python_paths = [
        root / "docs" / "conf.py",
        *[
            path
            for directory in (root / "src", root / "scripts")
            for path in sorted(directory.rglob("*.py"))
        ],
    ]
    python_errors = [
        error for path in python_paths for error in check_python(path=path)
    ]
    return [*markdown_errors, *python_errors]
