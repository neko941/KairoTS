"""Build the catalogue page (models, strategies, datasets, metrics) from the code and its docstrings.

Usage: python scripts/catalogue.py [--out PATH] [--json].
Without --out it writes docs/_build/html/catalogue/index.html.
Everything comes from the repository, read with `ast` (nothing is imported, so torch is not needed).
Rows come from the registry and each module's paper header and extra fields (contributing.md, Paper header).
Settings are each Config's own fields; config counts come from configs/.
The page itself is docs/catalogue/template.html, whose data slots this script fills.
The link preview image docs/catalogue/preview.png is copied next to the page.
`--json` prints the data instead of writing the page."""

import argparse
import ast
import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kairots._catalog import group_names  # noqa: E402
from kairots._docs import header  # noqa: E402
from kairots.limits import OneOf, Range  # noqa: E402
from kairots.registry import info, module, names  # noqa: E402

TEMPLATE = ROOT / "docs" / "catalogue" / "template.html"
PREVIEW = ROOT / "docs" / "catalogue" / "preview.png"
OUT = ROOT / "docs" / "_build" / "html" / "catalogue" / "index.html"
KINDS = (
    ("Model", "M", "models"),
    ("Strategy", "S", "strategies"),
    ("Dataset", "D", "data/sources"),
    ("Metric", "E", "metrics"),
)
# Config fields every model shares; the page lists only the rest as settings.
SHARED = {
    "name",
    "head",
    "input_length",
    "output_length",
    "input_channels",
    "output_channels",
    "num_classes",
    "seed",
}
SHORT = {
    "Conference on Neural Information Processing Systems": "NeurIPS",
    "International Conference on Learning Representations": "ICLR",
    "International Conference on Machine Learning": "ICML",
    "AAAI Conference on Artificial Intelligence": "AAAI",
    "Conference on Empirical Methods in Natural Language Processing": "EMNLP",
    "Transactions on Machine Learning Research": "TMLR",
    "ACM SIGKDD International Conference on Knowledge Discovery and Data Mining": "KDD",
    "Conference on Machine Learning and Systems": "MLSys",
    "International Conference on Artificial Intelligence and Statistics": "AISTATS",
    "preprint": "Preprint",
}
# Strategies that run without federation: a model limited to these runs locally only.
LOCAL = {"LocalOnly", "Centralized", "SplitNN"}
STATS = (
    ("g", "Granularity"),
    ("v", "Variates"),
    ("c", "Clients"),
    ("n", "Samples"),
    ("cv", "CV"),
    ("span", "Span"),
    ("dl", "Download"),
    ("x", "Data note"),
)
# A metric's error fields, from its docstring (the paper each Error source names).
ERROR = (
    ("type", "Error type"),
    ("sym", "Symmetry"),
    ("opt", "Optimal for"),
    ("cav", "Caveat"),
    ("src", "Error source"),
)
# What a metric reads from the run, named for the page.
READS = {
    "point_prediction": "Point forecast",
    "quantile_prediction": "Quantiles",
    "gaussian_prediction": "Gaussian",
    "samples": "Samples",
    "latent_prediction": "Latent",
    "labels": "Labels",
    "scores": "Scores",
    "anomaly_predictions": "Anomaly flags",
}
# Values copied from the dataset table of the SoftwareX 2026 paper cited in the README.
TABLE = " (SoftwareX 2026)"


def source(*, category: str, name: str) -> Path:
    """The file that defines a component."""
    dotted = ROOT / "src" / Path(*module(category=category, name=name).split("."))
    return (
        dotted.with_suffix(".py")
        if dotted.with_suffix(".py").is_file()
        else dotted / "__init__.py"
    )


def parsed(*, category: str, name: str) -> tuple[ast.Module, ast.ClassDef]:
    """A component's module and class; abstract families, which the registry skips, are read by file name."""
    try:
        path = source(category=category, name=name)
    except KeyError:
        path = ROOT / "src" / "kairots" / category / f"{name}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == name
    )
    return tree, node


def own_fields(*, node: ast.ClassDef) -> list[str]:
    """Fields declared in the class's own Config body, in order."""
    config = next(
        (
            item
            for item in node.body
            if isinstance(item, ast.ClassDef) and item.name == "Config"
        ),
        None,
    )
    if config is None:
        return []
    return [
        item.target.id
        for item in config.body
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
    ]


def _choices(*, tree: ast.Module, node: ast.ClassDef, value: ast.expr) -> Any:
    """`OneOf`'s argument as written: a literal, or a module or class constant."""
    if isinstance(value, ast.Name):
        for scope in (node.body, tree.body):
            for item in scope:
                targets = (
                    item.targets
                    if isinstance(item, ast.Assign)
                    else [item.target]
                    if isinstance(item, ast.AnnAssign) and item.value is not None
                    else []
                )
                if any(isinstance(t, ast.Name) and t.id == value.id for t in targets):
                    assert isinstance(item, (ast.Assign, ast.AnnAssign))
                    assert item.value is not None
                    return _choices(tree=tree, node=node, value=item.value)
        return None
    try:
        return ast.literal_eval(value)
    except ValueError:
        return None


def field_limits(*, tree: ast.Module, node: ast.ClassDef) -> dict[str, str]:
    """Each own Config field's declared limits as text (kairots.limits), read from its annotation."""
    config = next(
        (
            item
            for item in node.body
            if isinstance(item, ast.ClassDef) and item.name == "Config"
        ),
        None,
    )
    found: dict[str, str] = {}
    for item in config.body if config is not None else ():
        if not (isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)):
            continue
        declared: list[Range | OneOf] = []
        annotation, extras = item.annotation, []
        if (
            isinstance(annotation, ast.Subscript)
            and isinstance(annotation.value, ast.Name)
            and annotation.value.id == "Annotated"
            and isinstance(annotation.slice, ast.Tuple)
        ):
            annotation, *extras = annotation.slice.elts
        # A Literal counts as choices on its own or in `X | None`, as limits() reads it.
        if isinstance(annotation, ast.BinOp):
            sides = [
                side
                for side in (annotation.left, annotation.right)
                if not (isinstance(side, ast.Constant) and side.value is None)
            ]
            annotation = sides[0] if len(sides) == 1 else annotation
        if (
            isinstance(annotation, ast.Subscript)
            and isinstance(annotation.value, ast.Name)
            and annotation.value.id == "Literal"
        ):
            choices = _choices(tree=tree, node=node, value=annotation.slice)
            if choices is not None:
                declared.append(
                    OneOf(choices if isinstance(choices, tuple) else (choices,))
                )
        for part in extras:
            if not (isinstance(part, ast.Call) and isinstance(part.func, ast.Name)):
                continue
            if part.func.id == "Range":
                declared.append(
                    Range(
                        **{
                            keyword.arg: ast.literal_eval(keyword.value)
                            for keyword in part.keywords
                            if keyword.arg is not None
                        }
                    )
                )
            elif part.func.id == "OneOf" and part.args:
                choices = _choices(tree=tree, node=node, value=part.args[0])
                if choices is not None:
                    declared.append(OneOf(choices))
        if declared:
            found[item.target.id] = "; ".join(str(limit) for limit in declared)
    return found


def class_constant(*, node: ast.ClassDef, name: str, category: str) -> Any:
    """A constant as written, following `Other.NAME` references to another component."""
    for item in node.body:
        if isinstance(item, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in item.targets
        ):
            value = item.value
            if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
                _, other = parsed(category=category, name=value.value.id)
                return class_constant(node=other, name=value.attr, category=category)
            return ast.literal_eval(value)
    return None


def inherits(*, name: str, family: str) -> bool:
    """Whether a model class inherits `family`, following its bases through models/ and layers/."""
    for directory in ("models", "layers"):
        path = ROOT / "src" / "kairots" / directory / f"{name}.py"
        if path.is_file():
            break
    else:
        return False
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    node = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name), None
    )
    if node is None:
        return False
    bases = [base.id for base in node.bases if isinstance(base, ast.Name)]
    return family in bases or any(
        inherits(name=base, family=family) for base in bases if base != "Model"
    )


def config_uses() -> dict[tuple[str, str], int]:
    """How many configs select each component: model (also as a sweep value), strategy, data source, metric."""
    found: dict[tuple[str, str], set[str]] = {}

    def walk(
        value: object, path: tuple[str, ...]
    ) -> Iterator[tuple[tuple[str, ...], object]]:
        if isinstance(value, dict):
            for key, item in value.items():
                yield from walk(item, (*path, key))
        elif isinstance(value, list):
            for item in value:
                yield from walk(item, (*path, "[]"))
        else:
            yield path, value

    for path in sorted((ROOT / "configs").rglob("*.json")):
        for where, value in walk(json.loads(path.read_text(encoding="utf-8")), ()):
            joined = "/".join(where)
            kind = (
                "M"
                if joined == "model/name"
                or re.fullmatch(r"sweep(/\[\])?/model\.name/\[\]", joined)
                else "S"
                if joined == "strategy/name"
                else "D"
                if joined == "data/source/name"
                else "E"
                if re.fullmatch(
                    r"evaluation/(metrics/\w+/\[\]|selection_metric)", joined
                )
                else None
            )
            if kind and isinstance(value, str):
                found.setdefault((kind, value), set()).add(path.as_posix())
    return {key: len(paths) for key, paths in found.items()}


def year(*, fields: dict[str, str]) -> int | None:
    venue = re.search(r", (\d{4})$", fields.get("Venue", ""))
    if venue:
        return int(venue.group(1))
    arxiv = re.match(r"arXiv:(\d{2})\d{2}\.", fields.get("Preprint", ""))
    return 2000 + int(arxiv.group(1)) if arxiv else None


def paper(*, fields: dict[str, str], codes: list[str]) -> dict[str, Any]:
    """The paper columns of a model or strategy row; datasets leave them empty."""
    value = lambda key: "" if fields.get(key, "none") == "none" else fields[key]  # noqa: E731
    venue = value("Venue").rsplit(", ", 1)[0]
    return {
        "venue": SHORT.get(venue, venue),
        "title": value("Title"),
        "authors": value("Authors"),
        "pre": value("Preprint"),
        "code": codes[-1] if codes else "",
    }


def links(*, fields: dict[str, str], codes: list[str]) -> dict[str, str]:
    """Preprint, published, OpenReview, code and slides links of a component, when it has them."""
    found = {}
    preprint = fields.get("Preprint", "none")
    if preprint.startswith("arXiv:"):
        found["pre"] = "https://arxiv.org/abs/" + preprint.removeprefix("arXiv:")
    if fields.get("DOI", "none") != "none":
        found["pub"] = "https://doi.org/" + fields["DOI"]
    elif "Published" in fields:
        found["pub"] = fields["Published"]
    if "OpenReview" in fields:
        found["rev"] = fields["OpenReview"]
    elif preprint.startswith("openreview:"):
        found["rev"] = "https://openreview.net/forum?id=" + preprint.removeprefix(
            "openreview:"
        )
    if codes:
        found["code"] = codes[-1]
    if "Slides" in fields:
        found["sl"] = fields["Slides"]
    return found


def strategy_path(*, node: ast.ClassDef, group: str) -> str:
    """A strategy's family branches, from its abstract parent classes (Traditional is the default trunk)."""

    def chains(item: ast.ClassDef) -> list[str]:
        out = []
        for base in item.bases:
            name = ast.unparse(base)
            if name == "Strategy":
                continue
            sub = chains(parsed(category="strategies", name=name)[1])
            out += [f"{chain} > {name}" for chain in sub] if sub else [name]
        return out

    branches = [chain.removeprefix("Traditional > ") for chain in chains(node)]
    path = ", ".join(branches)
    # A plain trunk says nothing about a non-federated group, so the group names it.
    if path in {"Traditional", "NonFederated"} and group not in {
        "Federated",
        "Personalized",
    }:
        return group
    return path


def build() -> dict[str, Any]:
    """Rows and side tables the page reads, in its own field names."""
    uses = config_uses()
    repository = os.environ.get("GITHUB_REPOSITORY", "neko941/kairots")
    width_models = [
        name
        for name in names(category="models")
        if inherits(name=name, family="Sliceable")
    ]
    rows: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    complexity: dict[str, dict[str, str]] = {}
    stats: dict[str, dict[str, Any]] = {}
    link_table: dict[str, dict[str, str]] = {}
    for kind, initial, category in KINDS:
        listed = names(category=category)
        for index, name in enumerate(listed, start=1):
            tree, node = parsed(category=category, name=name)
            docstring = ast.get_docstring(tree) or ""
            pairs = header(docstring=docstring)
            fields = {key: value for key, value in pairs if key != "Code"}
            codes = [value for key, value in pairs if key == "Code" and value != "none"]
            constants = info(category=category, name=name)
            group: str = str(constants.get("GROUP", ""))
            # A model lists every family it combines; most have one.
            family: str | list[str] = (
                [g for g in group_names(constants=constants) if g]
                if kind == "Model"
                else group
            )
            row: dict[str, Any] = {
                "kind": kind,
                "name": name,
                "year": None,
                "family": family,
                "tasks": list(constants.get("TASKS", ())),
                "cov": [],
                "nan": None,
                "width": None,
                "fed": "",
                "limit": "",
                "venue": "",
                "title": "",
                "authors": "",
                "pre": "",
                "code": "",
                "configs": uses.get((initial, name), 0),
                "knobs": [],
                "lim": {},
                "pid": "",
                "about": docstring.split("\n", 1)[0],
                "id": index,
            }
            if kind != "Dataset":
                row["year"] = year(fields=fields)
                row.update(paper(fields=fields, codes=codes))
                row["pid"] = "" if fields.get("ID", "none") == "none" else fields["ID"]
                row["knobs"] = [
                    field
                    for field in own_fields(node=node)
                    if field not in SHARED or kind != "Model"
                ]
                row["knobs"] = [field for field in row["knobs"] if field != "name"]
                # Allowed values of the settings that declare them, shown beside each.
                allowed = field_limits(tree=tree, node=node)
                row["lim"] = {
                    field: allowed[field] for field in row["knobs"] if field in allowed
                }
            if kind == "Model":
                declared = class_constant(node=node, name="TASKS", category=category)
                if declared is None:
                    # Tasks found from the model's methods; the docstring says which the paper covers.
                    wanted = [
                        task.strip().title().replace(" ", "")
                        for task in fields.get("Tasks", "").split(",")
                    ]
                    declared = [task for task in wanted if task in row["tasks"]] or row[
                        "tasks"
                    ]
                row["tasks"] = list(declared)
                row["cov"] = list(constants.get("COVARIATES", ()))
                row["nan"] = bool(constants.get("MASKS", False))
                row["width"] = name in width_models
                strategies = constants.get("STRATEGIES")
                row["fed"] = (
                    "local" if strategies and set(strategies) <= LOCAL else "yes"
                )
                backbones = constants.get("BACKBONES")
                row["limit"] = "on " + ", ".join(backbones) if backbones else ""
                if "Time complexity" in fields:
                    complexity[name] = {
                        "t": fields["Time complexity"],
                        "m": fields.get("Memory complexity", ""),
                        "s": fields.get("Test steps", ""),
                    }
            elif kind == "Strategy":
                path = strategy_path(node=node, group=group)
                tasks = list(constants.get("TASKS", ()))
                models = list(
                    class_constant(node=node, name="MODELS", category=category) or ()
                )
                # A family name stands for the models that inherit it.
                sliceable = models == ["Sliceable"]
                if sliceable:
                    models = list(width_models)
                limit = ["/".join(tasks)] if tasks else []
                if models:
                    limit.append(
                        f"{len(models)} width models"
                        if sliceable
                        else ", ".join(models)
                    )
                row.update(
                    family=group if path == group else f"{group} › {path}",
                    fed=group,
                    limit="; ".join(limit),
                    skind=group,
                    path=path,
                    tlimit=tasks,
                    mlimit=models,
                )
            elif kind == "Metric":
                needs = list(constants.get("NEEDS", ()))
                row.update(
                    family=[READS[need] for need in needs if need in READS],
                    needs=needs,
                    roles=list(constants.get("ROLES", ())),
                    dir=constants.get("DIRECTION", ""),
                    test=tuple(constants.get("PHASES", ())) == ("test",),
                    err={key: fields[field] for key, field in ERROR if field in fields},
                )
            else:
                fields_seen = own_fields(node=node)
                row["variants"] = "variant" in fields_seen or "member" in fields_seen
                row["limit"] = "variants" if row["variants"] else ""
                entry: dict[str, Any] = {}
                marked = []
                for key, field in STATS:
                    if field in fields:
                        value = fields[field]
                        if value.endswith(TABLE):
                            value = value.removesuffix(TABLE)
                            marked.append(key)
                        entry[key] = value
                if marked:
                    entry["F"] = marked
                if entry:
                    stats[name] = entry
            found = links(fields=fields, codes=codes)
            if found:
                link_table[f"{initial}:{name}"] = found
            relative = source(category=category, name=name).relative_to(ROOT).as_posix()
            sources[f"{initial}:{name}"] = (
                f"https://github.com/{repository}/blob/main/{relative}"
            )
            rows.append(row)
    # Combining (RowConcat, ColumnConcat and the like) is a setting of each
    # dataset, `data.source.combine`, so the page shows it on every dataset.
    combine = []
    for name in names(category="data/combined"):
        tree, _ = parsed(category="data/combined", name=name)
        summary = (ast.get_docstring(tree) or "").split("\n", 1)[0].replace("`", "")
        about = summary.split(": ", 1)[-1]
        relative = source(category="data/combined", name=name).relative_to(ROOT)
        combine.append(
            {
                "name": name,
                "about": about[:1].upper() + about[1:],
                "src": f"https://github.com/{repository}/blob/main/{relative.as_posix()}",
            }
        )
    return {
        "ALL": rows,
        "SRC": sources,
        "CX": complexity,
        "DS": stats,
        "LK": link_table,
        "COMB": combine,
    }


def fill(*, data: dict[str, Any]) -> str:
    """The template with each `/*@NAME*/null` slot replaced by its data."""
    page = TEMPLATE.read_text(encoding="utf-8")
    for key, value in data.items():
        slot = f"/*@{key}*/null"
        if page.count(slot) != 1:
            raise ValueError(f"template must hold {slot} once")
        page = page.replace(slot, json.dumps(value, ensure_ascii=False))
    return page


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--json", action="store_true", help="print the data instead")
    arguments = parser.parse_args()
    data = build()
    if arguments.json:
        print(json.dumps(data, ensure_ascii=False, indent=1))
        return 0
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(fill(data=data), encoding="utf-8")
    (arguments.out.parent / PREVIEW.name).write_bytes(PREVIEW.read_bytes())
    counts = {
        kind: sum(row["kind"] == kind for row in data["ALL"]) for kind, _, _ in KINDS
    }
    print(
        f"{arguments.out}: "
        + ", ".join(f"{count} {kind.lower()} rows" for kind, count in counts.items())
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
