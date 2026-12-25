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
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kairots._catalog import group_names  # noqa: E402
from kairots._docs import header  # noqa: E402
from kairots._facts import (  # noqa: E402
    SHARED,
    class_constant,
    config_uses,
    field_limits,
    inherits,
    links,
    own_fields,
    parsed,
    source_file,
    strategy_path,
    year,
)
from kairots.registry import info, names  # noqa: E402

TEMPLATE = ROOT / "docs" / "catalogue" / "template.html"
PREVIEW = ROOT / "docs" / "catalogue" / "preview.png"
OUT = ROOT / "docs" / "_build" / "html" / "catalogue" / "index.html"
KINDS = (
    ("Model", "M", "models"),
    ("Strategy", "S", "strategies"),
    ("Dataset", "D", "data/sources"),
    ("Metric", "E", "metrics"),
)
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


def build() -> dict[str, Any]:
    """Rows and side tables the page reads, in its own field names."""
    uses = config_uses(root=ROOT)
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
                list(
                    dict.fromkeys(
                        name.split(" > ")[0]
                        for name in group_names(constants=constants)
                        if name
                    )
                )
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
                "configs": len(uses.get((category, name), ())),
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
                row["branches"] = list(group_names(constants=constants))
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
                    group=group,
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
            # The Sphinx page sits beside the catalogue on the published site.
            link_table[f"{initial}:{name}"] = {
                "page": f"../reference/components/{category}/{name}.html",
                **links(fields=fields, codes=codes),
            }
            relative = (
                source_file(category=category, name=name).relative_to(ROOT).as_posix()
            )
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
        relative = source_file(category="data/combined", name=name).relative_to(ROOT)
        combine.append(
            {
                "name": name,
                "about": about[:1].upper() + about[1:],
                "src": f"https://github.com/{repository}/blob/main/{relative.as_posix()}",
            }
        )
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return {
        "VERSION": project["project"]["version"],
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
