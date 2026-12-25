"""Write one MyST page per component and one index page per category, from `kairots._facts`.

A section with nothing to show is left out, never shown empty."""

from __future__ import annotations

import ast
import functools
import json
import os
import posixpath
import re
import subprocess
from pathlib import Path
from typing import Any

from kairots.__main__ import experiments
from kairots._catalog import group_names, groups
from kairots._facts import (
    SELECT_PATH,
    SHARED,
    Facts,
    Setting,
    category_facts,
    inherits,
    links,
    parsed,
    settings,
    strategy_path,
)
from kairots._support import sections
from kairots.registry import catalog, compatible, get, names

ROOT = Path(__file__).parents[1]
REFERENCE = Path(__file__).parent / "reference"
CATALOGUE_TAB = {
    "models": "models",
    "strategies": "strategies",
    "data/sources": "datasets",
    "metrics": "metrics",
}
ABOUT = {
    "adaptation": "Update a trained model while it is being tested.",
    "augmentations": "Change training inputs to add variety.",
    "data/combined": "Reshape or join datasets.",
    "data/partitions": "Divide the data among clients.",
    "data/sources": "Read a dataset.",
    "data/splits": "Cut the data into training, validation and test parts.",
    "data/stores": "Keep the prepared data on disk.",
    "data/views": "Decide which examples each training round sees.",
    "environments": "Simulate the world a control policy acts in.",
    "evaluation": "Decide how and when a model is scored.",
    "initializers": "Set the weights a run starts from.",
    "learners": "Fit a model on one client's data.",
    "metrics": "Score predictions, or serve as the training loss.",
    "models": "Map an input window to an output.",
    "optimizers": "Turn gradients into weight updates.",
    "replay": "Keep past examples for continual learning.",
    "runtime/executors": "Run clients one after another or in parallel.",
    "scalers": "Put values on a common scale.",
    "schedulers": "Change the learning rate during training.",
    "strategies": "Decide what clients train, send and combine.",
    "tasks": "Define the input, the target and the output head.",
    "topologies": "Decide which clients talk to each other.",
    "training": "Decide the order in which training data arrives.",
}
# What a metric reads from the run, named for readers.
READS = {
    "point_prediction": "point forecast",
    "quantile_prediction": "quantiles",
    "gaussian_prediction": "Gaussian parameters",
    "samples": "samples",
    "latent_prediction": "latent prediction",
    "labels": "labels",
    "scores": "scores",
    "anomaly_predictions": "anomaly flags",
    "anomaly_scores": "anomaly scores",
}
# Header fields shown as links or in the reference, not as plain rows.
LINKED = {"DOI", "Preprint", "Code", "Published", "OpenReview", "Slides"}
SHAPE = {"input_channels": 7, "input_length": 96, "output_length": 96}
TABLE_NOTE = " (SoftwareX 2026)"


def _cell(*, value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _plain(*, value: object) -> str:
    """A constant for readers: a tuple as a comma list, a one-value condition as `path` = value."""
    if isinstance(value, dict):
        return "; ".join(
            f"`{path}` is {' or '.join(f'`{json.dumps(item)}`' for item in allowed)}"
            for path, allowed in value.items()
        )
    if isinstance(value, (tuple, list)):
        return ", ".join(map(str, value))
    return str(value)


@functools.cache
def _sha() -> str:
    """The commit source links pin to: the build commit, else the local HEAD."""
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    found = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    return found.stdout.strip() or "main"


def _github(*, path: str) -> str:
    repository = os.environ.get("GITHUB_REPOSITORY", "neko941/KairoTS")
    return f"[`{path}`](https://github.com/{repository}/blob/{_sha()}/{path})"


def _links(*, category: str, wanted: list[str], origin: str) -> str:
    """Links to component pages, written from a page of category `origin`."""
    base = posixpath.relpath(f"components/{category}", f"components/{origin}")
    return ", ".join(f"[{name}]({base}/{name}.md)" for name in wanted)


@functools.cache
def _width_models() -> tuple[str, ...]:
    return tuple(
        name
        for name in names(category="models")
        if inherits(name=name, family="Sliceable")
    )


@functools.cache
def parameters(*, name: str) -> int | None:
    """A model's parameter count at the reference shape; None when it needs an extra or another shape."""
    component = get(category="models", name=name)
    if hasattr(component, "EXTRA"):
        return None
    fields = {setting.field for setting in settings(component=component)}
    values = {key: value for key, value in SHAPE.items() if key in fields}
    try:
        model = component(config=component.Config(**values))
        return sum(parameter.numel() for parameter in model.parameters())
    except ArithmeticError, KeyError, RuntimeError, TypeError, ValueError:
        return None


def _shares_task(*, first: dict[str, Any], second: dict[str, Any]) -> bool:
    if "TASKS" not in first or "TASKS" not in second:
        return True
    return bool(set(first["TASKS"]) & set(second["TASKS"]))


def partners(*, facts: Facts, category: str) -> list[str]:
    """Components of `category` that share a task with this one and pass `registry.compatible`."""
    key = {
        "models": "model",
        "strategies": "strategy",
        "data/sources": "source",
        "initializers": "initializer",
    }
    return [
        name
        for name, constants in catalog()[category].items()
        if _shares_task(first=facts.constants, second=constants)
        and compatible(**{key[facts.category]: facts.name, key[category]: name}) is None
    ]


def _works_with(*, facts: Facts) -> list[str]:
    """What this component can be combined with, by the rules the config loader runs."""
    origin = facts.category
    lines = []

    def add(*, label: str, category: str, wanted: list[str]) -> None:
        every = names(category=category)
        rest = [name for name in every if name not in wanted]
        base = posixpath.relpath(f"components/{category}", f"components/{origin}")
        if not wanted:
            text = "none"
        elif len(rest) < min(len(wanted), 12):
            text = f"all {len(every)} in [`{category}`]({base}/index.md)"
            if rest:
                text += f" except {_links(category=category, wanted=rest, origin=origin)}"
        else:
            text = _links(category=category, wanted=wanted, origin=origin)
        lines.append(f"- {label}: {text}.")

    if origin not in {"models", "strategies", "data/sources", "metrics", "tasks"}:
        return []
    if origin != "tasks":
        tasks = list(facts.constants.get("TASKS", names(category="tasks")))
        add(label="Tasks", category="tasks", wanted=tasks)
    if origin == "models":
        for label, category in (
            ("Strategies", "strategies"),
            ("Datasets", "data/sources"),
            ("Initializers", "initializers"),
        ):
            add(
                label=label,
                category=category,
                wanted=partners(facts=facts, category=category),
            )
    elif origin == "strategies":
        for label, category in (("Models", "models"), ("Datasets", "data/sources")):
            add(
                label=label,
                category=category,
                wanted=partners(facts=facts, category=category),
            )
    elif origin == "data/sources":
        for label, category in (("Models", "models"), ("Strategies", "strategies")):
            add(
                label=label,
                category=category,
                wanted=partners(facts=facts, category=category),
            )
        combined = [
            name
            for name, constants in catalog()["data/combined"].items()
            if _shares_task(first=facts.constants, second=constants)
        ]
        add(label="Combining options", category="data/combined", wanted=combined)
    elif origin == "tasks":
        for label, category in (
            ("Models", "models"),
            ("Metrics", "metrics"),
            ("Datasets", "data/sources"),
        ):
            add(
                label=label,
                category=category,
                wanted=list(names(category=category, task=facts.name)),
            )
    return lines


@functools.cache
def _tests() -> dict[str, str]:
    return {
        path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "tests").rglob("test_*.py"))
    }


@functools.cache
def _variants() -> dict[str, list[dict[str, Any]]]:
    """The extra settings `scripts/fingerprint.py` runs each model with."""
    tree = ast.parse((ROOT / "scripts/fingerprint.py").read_text(encoding="utf-8"))
    return next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "VARIANTS"
        and node.value is not None
    )


def _checked_by(*, facts: Facts) -> list[str]:
    """Tests that import or quote the component's name, its own test file first."""
    name = re.escape(facts.name)
    mention = re.compile(rf'"{name}"|\bimport {name}\b|\b{name}\.Config\b')
    found = [
        path
        for path, text in _tests().items()
        if path.endswith(f"/test_{facts.name}.py") or mention.search(text)
    ]
    found.sort(key=lambda path: not path.endswith(f"/test_{facts.name}.py"))
    lines = [f"- {_github(path=path)}" for path in found[:8]]
    if len(found) > 8:
        lines.append(f"- {len(found) - 8} more test files")
    if facts.category == "models":
        variants = _variants().get(facts.name, [])
        extra = f" and {len(variants)} more settings" if variants else ""
        lines.append(
            f"- {_github(path='scripts/fingerprint.py')}: seeded weights, outputs and gradients with the default settings{extra}"
        )
    return lines


@functools.cache
def _config(*, path: str) -> dict[str, Any]:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def example(*, facts: Facts) -> str | None:
    """The shortest example config that selects the component; a paper config only when no example does."""
    return min(
        facts.configs,
        key=lambda path: ("reproduces" in _config(path=path), (ROOT / path).stat().st_size),
        default=None,
    )  # fmt: skip


@functools.cache
def _bases() -> tuple[str, ...]:
    """Example configs without a sweep, shortest first."""
    paths = [
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "configs/examples").rglob("*.json")
    ]
    return tuple(
        sorted(
            (
                path
                for path in paths
                if not {"sweep", "reasoning"} & set(_config(path=path))
            ),
            key=lambda path: ((ROOT / path).stat().st_size, path),
        )
    )


def usage(*, facts: Facts) -> str | None:
    """A command that runs the component: its example config, else the first base config the loader accepts it in."""
    found = example(facts=facts)
    if found is not None:
        return f"python -m kairots --config {found}"
    path = SELECT_PATH.get(facts.category)
    if path is None:
        return None
    for base in _bases():
        override = [f"--{path}.name", facts.name]
        try:
            experiments(path=str(ROOT / base), arguments=override)
        except KeyError, TypeError, ValueError, SystemExit:
            continue
        return f"python -m kairots --config {base} {' '.join(override)}"
    return None


def _family(*, facts: Facts) -> str:
    group = ", ".join(name for name in group_names(constants=facts.constants) if name)
    if facts.category != "strategies":
        return group
    _, node = parsed(category="strategies", name=facts.name)
    path = strategy_path(node=node, group=group)
    return group if path == group else f"{group} > {path}"


def _models_needed(*, facts: Facts) -> str:
    wanted = facts.constants.get("MODELS", ())
    return ", ".join(
        f"width models ({len(_width_models())})" if name == "Sliceable" else name
        for name in wanted
    )


def _fact_rows(*, facts: Facts) -> list[tuple[str, str]]:
    constants = facts.constants
    rows = [("Category", f"[`{facts.category}`](index.md)")]
    rows.append(("Family", _family(facts=facts)))
    path = SELECT_PATH.get(facts.category)
    if path is not None:
        key = path.rsplit(".", 1)[-1]
        rows.append(
            (
                "Select with",
                f'`"{key}": {{"name": "{facts.name}"}}` or `--{path}.name {facts.name}`',
            )
        )
    elif facts.category == "metrics":
        metric = "metric" in constants.get("ROLES", ("metric",))
        rows.append(
            (
                "Select with",
                f'`"evaluation": {{"metrics": {{"test": ["{facts.name}"]}}}}`'
                if metric
                else f"`--evaluation.loss {facts.name}`",
            )
        )
    rows.append(("Class", f"[`{facts.module}.{facts.name}`](#api)"))
    rows.append(("Source", _github(path=facts.source_path)))
    if "EXTRA" in constants:
        rows.append(("Install", f"`pip install 'kairots[{constants['EXTRA']}]'`"))
    rows += [
        (key, value)
        for key, value in facts.header
        if value != "none" and key not in LINKED | {"Family", "Tasks", "ID"}
    ]
    fields = {key: value for key, value in facts.header if key != "Code"}
    found = links(fields=fields, codes=[])
    for key, label, text in (
        ("pub", "Published", facts.field(key="DOI") or "publisher page"),
        ("pre", "Preprint", facts.field(key="Preprint")),
        ("rev", "OpenReview", "forum"),
        ("sl", "Slides", "slides"),
    ):
        if key in found:
            rows.append((label, f"[{text}]({found[key]})"))
    for code in facts.codes:
        short = re.sub(r"^https://github\.com/|(?<=/tree/.{8}).*$", "", code)
        rows.append(("Official code", f"[{short}]({code})"))
    if facts.category == "models":
        count = parameters(name=facts.name)
        if count is not None:
            rows.append(
                (
                    "Parameters",
                    f"{count:,} (default settings, 7 channels, input length 96, output length 96)",
                )
            )
        rows.append(("Covariates", _plain(value=constants.get("COVARIATES", ()))))
        rows.append(("Missing values", "reads masks" if constants.get("MASKS") else ""))
        rows.append(("Backbones", _plain(value=constants.get("BACKBONES", ()))))
        if facts.name in _width_models():
            cutting = [
                name
                for name, values in catalog()["strategies"].items()
                if "Sliceable" in values.get("MODELS", ())
            ]
            rows.append(
                (
                    "Width-sliceable",
                    "by "
                    + _links(
                        category="strategies", wanted=cutting, origin=facts.category
                    ),
                )
            )
    elif facts.category == "strategies":
        rows.append(("Models needed", _models_needed(facts=facts)))
        rows.append(("Sources needed", _plain(value=constants.get("SOURCES", ()))))
        if constants.get("CLIENT_MODEL"):
            rows.append(("Client model", "each client may train its own model"))
    elif facts.category == "metrics":
        rows.append(("Reads", _reads(facts=facts)))
        rows.append(("Better", _direction(facts=facts)))
        rows.append(("Roles", _plain(value=constants.get("ROLES", ()))))
        rows.append(("Phases", _plain(value=constants.get("PHASES", ()))))
    elif facts.category == "tasks":
        rows.append(("Model head", f"`{constants.get('HEAD', '')}`"))
        rows.append(
            (
                "Default loss",
                _links(
                    category="metrics", wanted=[constants["LOSS"]], origin=facts.category
                )
                if "LOSS" in constants
                else "",
            )
        )
        rows.append(
            (
                "Default metrics",
                _links(
                    category="metrics",
                    wanted=list(constants.get("METRICS", ())),
                    origin=facts.category,
                ),
            )
        )
    seen = facts.field(key="Pretraining data")
    overlap = [name for name in names(category="data/sources") if re.search(rf"\b{name}\b", seen)]  # fmt: skip
    if overlap:
        rows.append(
            (
                "Seen in pretraining",
                _links(category="data/sources", wanted=overlap, origin=facts.category),
            )
        )
    rows.append(("Needs", _plain(value=constants.get("REQUIRES", {}))))
    return [(key, value) for key, value in rows if value]


def _reads(*, facts: Facts) -> str:
    return ", ".join(
        READS[need] for need in facts.constants.get("NEEDS", ()) if need in READS
    )


def _direction(*, facts: Facts) -> str:
    return {"min": "lower", "max": "higher", "zero": "closer to 0"}.get(
        facts.constants.get("DIRECTION", ""), ""
    )


def _settings_table(*, rows: list[Setting]) -> list[str]:
    lines = ["| Field | Type | Default | Allowed values |", "|---|---|---|---|"]
    for row in rows:
        cells = [f"`{_cell(value=text)}`" for text in (row.field, row.kind)]
        # A long default, such as a dataset's channel list, would stretch the table.
        default = (
            row.default if len(row.default) <= 80 else row.default[:77].rstrip() + "..."
        )
        cells += [f"`{_cell(value=default)}`", _cell(value=row.allowed)]
        lines.append(f"| {' | '.join(cells)} |")
    return lines


def _details(*, title: str, lines: list[str]) -> list[str]:
    return ["<details>", f"<summary>{title}</summary>", "", *lines, "", "</details>"]


def _sweep(*, values: dict[str, Any]) -> str:
    axes = values.get("sweep", {})
    return " × ".join(
        ", ".join(
            f"{field.rsplit('.', 1)[-1]} {'/'.join(map(str, column))}"
            for field, column in axis.items()
        )
        for axis in (axes if isinstance(axes, list) else [axes])
        if axis
    )


def _reproduces(*, facts: Facts) -> list[str]:
    rows = []
    for path in facts.configs:
        block = _config(path=path).get("reproduces")
        if block is not None:
            sweep = _cell(value=_sweep(values=_config(path=path))) or "-"
            rows.append(f"| {_github(path=path)} | {sweep} | {_cell(value=block['paper'])} |")  # fmt: skip
    if not rows:
        return []
    table = ["| Config | Sweep | Paper |", "|---|---|---|", *rows]
    return table if len(rows) <= 8 else _details(title=f"{len(rows)} configs", lines=table)


def _split_body(*, body: str) -> tuple[str, str]:
    """A docstring body without its "Differences ...:" part, and that part; it runs to the next line that ends in a colon."""
    found = re.search(
        r"^((?:Differences|These points differ)[^\n]*:\n.*?)(?=^[A-Z][^\n]*:\n|\Z)",
        body,
        re.M | re.S,
    )
    if found is None:
        return body, ""
    return (body[: found.start()] + body[found.end() :]).strip(), found[1].strip()


def _reference(*, facts: Facts) -> list[str]:
    title = facts.field(key="Title")
    if not title:
        return []
    parts = [facts.field(key="Authors").removesuffix("."), f"*{title}*"]
    parts.append(facts.field(key="Venue"))
    text = ". ".join(part for part in parts if part) + "."
    if facts.field(key="DOI"):
        text += f" DOI [{facts.field(key='DOI')}](https://doi.org/{facts.field(key='DOI')})."
    preprint = facts.field(key="Preprint")
    if preprint.startswith("arXiv:"):
        text += f" [{preprint}](https://arxiv.org/abs/{preprint.removeprefix('arXiv:')})."
    return [text]


def page_text(*, facts: Facts) -> str:
    """One component page, in the fixed section order."""
    lines = [f"# {facts.name}", "", facts.summary, ""]

    def section(*, title: str, body: list[str]) -> None:
        if body:
            lines.extend([f"## {title}", "", *body, ""])

    section(
        title="Facts",
        body=["| | |", "|---|---|"]
        + [
            f"| {key} | {_cell(value=value)} |" for key, value in _fact_rows(facts=facts)
        ],
    )
    command = usage(facts=facts)
    section(title="Usage", body=["```bash", command, "```"] if command else [])
    found = settings(component=get(category=facts.category, name=facts.name))
    shared = [
        row for row in found if facts.category == "models" and row.field in SHARED
    ]
    own = [row for row in found if row not in shared]
    body = _settings_table(rows=own) if own else []
    if shared:
        body += ["", *_details(title="Settings every model shares", lines=_settings_table(rows=shared))]  # fmt: skip
    section(title="Settings", body=body)
    path = example(facts=facts)
    if path is not None:
        text = (ROOT / path).read_text(encoding="utf-8").strip()
        section(
            title="Example config",
            body=_details(title=path, lines=["```json", text, "```"]),
        )
    section(title="Works with", body=_works_with(facts=facts))
    section(title="Reproduces", body=_reproduces(facts=facts))
    how, differences = _split_body(body=facts.body)
    section(title="How it works", body=[how] if how else [])
    section(
        title="Differences from the paper", body=[differences] if differences else []
    )
    section(title="Checked by", body=_checked_by(facts=facts))
    section(title="References", body=_reference(facts=facts))
    dotted = f"{facts.module}.{facts.name}"
    config = [f".. autoclass:: {dotted}.Config"] if found else []
    section(
        title="API",
        body=[
            "```{eval-rst}",
            f".. autoclass:: {dotted}",
            "   :members:",
            "   :exclude-members: Config",
            "",
            *config,
            "```",
        ],
    )
    return "\n".join(lines)


COLUMNS = {
    "models": "Model | Family | Tasks | Year | Venue | Parameters | Time | Memory | Covariates | Missing values | Width-sliceable | Configs",
    "strategies": "Strategy | Family | Tasks | Models needed | Sources needed | Client model | Year | Venue | Configs",
    "data/sources": "Dataset | Group | Granularity | Variates | Clients | Samples | Span | Download | Variants | Licence | Configs",
    "metrics": "Metric | Family | Reads | Better | Roles | Test only | Error type | Symmetry",
    "tasks": "Task | Model head | Models | Metrics | Summary",
}
OTHER_COLUMNS = "Name | Group | Summary | Tasks or phases | Year"


def index_row(*, facts: Facts) -> list[str]:
    """One component's cells after its name, in the order of its category's columns."""
    constants = facts.constants
    tasks = _plain(value=constants.get("TASKS", ())) or "any"
    fields = {setting.field for setting in settings(component=get(category=facts.category, name=facts.name))}  # fmt: skip
    if facts.category == "models":
        count = parameters(name=facts.name)
        cells = [
            _family(facts=facts),
            tasks,
            facts.year or "",
            facts.field(key="Venue"),
            "" if count is None else f"{count:,}",
            facts.field(key="Time complexity"),
            facts.field(key="Memory complexity"),
            _plain(value=constants.get("COVARIATES", ())),
            "yes" if constants.get("MASKS") else "",
            "yes" if facts.name in _width_models() else "",
            len(facts.configs),
        ]
    elif facts.category == "strategies":
        cells = [
            _family(facts=facts),
            tasks,
            _models_needed(facts=facts),
            _plain(value=constants.get("SOURCES", ())),
            "yes" if constants.get("CLIENT_MODEL") else "",
            facts.year or "",
            facts.field(key="Venue"),
            len(facts.configs),
        ]
    elif facts.category == "data/sources":
        cells = [
            _family(facts=facts),
            *(
                facts.field(key=key).removesuffix(TABLE_NOTE)
                for key in ("Granularity", "Variates", "Clients", "Samples", "Span")
            ),
            facts.field(key="Download"),
            "yes" if {"variant", "member"} & fields else "",
            facts.field(key="Licence"),
            len(facts.configs),
        ]
    elif facts.category == "metrics":
        cells = [
            _family(facts=facts),
            _reads(facts=facts),
            _direction(facts=facts),
            _plain(value=constants.get("ROLES", ())),
            "yes" if constants.get("PHASES") == ("test",) else "",
            facts.field(key="Error type"),
            facts.field(key="Symmetry"),
        ]
    elif facts.category == "tasks":
        cells = [
            f"`{constants.get('HEAD', '')}`",
            len(names(category="models", task=facts.name)),
            len(names(category="metrics", task=facts.name)),
            facts.summary,
        ]
    else:
        cells = [
            _family(facts=facts),
            facts.summary,
            _plain(value=constants.get("TASKS", constants.get("PHASES", ()))) or "any",
            facts.year or "",
        ]
    return [_cell(value=cell) for cell in cells]


def index_text(*, category: str, facts: list[Facts]) -> str:
    """A category's index: one table, largest family first, and links to every page."""
    order = groups(components=catalog()[category])
    facts = sorted(
        facts,
        key=lambda item: (order.index(group_names(constants=item.constants)[0]), item.name),
    )  # fmt: skip
    columns = COLUMNS.get(category, OTHER_COLUMNS)
    lines = [f"# `{category}`", "", ABOUT.get(category, ""), ""]
    tab = CATALOGUE_TAB.get(category)
    if tab:
        up = "../" * (category.count("/") + 3)
        lines += [
            f'<p><a href="{up}catalogue/index.html#{tab}">Open in the catalogue</a> to filter and sort.</p>',
            "",
        ]
    if category == "models":
        lines += [
            "Parameters are counted with default settings at 7 channels, input length 96 and output length 96.",
            "Time and memory are training complexity in the input length `L`.",
            "A blank cell means the value is not known.",
            "",
        ]
    lines += [f"| {columns} |", "|" + "---|" * (columns.count(" | ") + 1)]
    for item in facts:
        cells = " | ".join(index_row(facts=item))
        lines.append(f"| [{item.name}]({item.name}.md) | {cells} |")
    toctree = [f"{item.name}.md" for item in facts]
    return "\n".join([*lines, "", "```{toctree}", ":hidden:", "", *toctree, "```", ""])


def write_pages() -> None:
    """Regenerate every component page, every category index and the all-components page."""
    for path in (REFERENCE / "components").rglob("*.md"):
        path.unlink()
    for category in catalog():
        directory = REFERENCE / "components" / category
        directory.mkdir(parents=True, exist_ok=True)
        facts = category_facts(category=category, root=ROOT)
        for item in facts:
            (directory / f"{item.name}.md").write_text(
                page_text(facts=item), encoding="utf-8"
            )
        (directory / "index.md").write_text(
            index_text(category=category, facts=facts), encoding="utf-8"
        )
    total = sum(map(len, catalog().values()))
    (REFERENCE / "catalog.md").write_text(
        "\n".join(
            [
                "# All components",
                "",
                f"KairoTS has {total} selectable components in {len(catalog())} categories.",
                "Each category opens a table of its components, and each component has a page.",
                "`python -m kairots list` prints the same list.",
                "",
                *_overview(prefix="", level="##"),
                "```{toctree}",
                ":hidden:",
                "",
                *(
                    f"components/{category}/index"
                    for _, listed in sections()
                    for category in listed
                ),
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    # The start page includes this table; the menu lists the categories under All components.
    (REFERENCE.parent / "_categories.md").write_text(
        "\n".join([*_overview(prefix="reference/", level="##"), ""]), encoding="utf-8"
    )


def _overview(*, prefix: str, level: str) -> list[str]:
    """Every category with its count and purpose, under the sections of the support page."""
    lines = []
    for title, listed in sections():
        lines += [
            f"{level} {title}",
            "",
            "| Category | Components | Purpose |",
            "|---|---|---|",
        ]
        lines += [
            f"| [`{category}`]({prefix}components/{category}/index.md) | {len(catalog()[category])} | {ABOUT.get(category, '')} |"
            for category in listed
        ]
        lines.append("")
    return lines
