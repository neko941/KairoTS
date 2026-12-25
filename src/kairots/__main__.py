"""CLI overlay on the common experiment config path."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from dataclasses import asdict
from itertools import product
from math import prod
from pathlib import Path
from typing import Any, get_args, get_type_hints

from kairots import __version__
from kairots._docs import check_docs
from kairots._facts import settings
from kairots.analysis.landscape import Config as LandscapeConfig
from kairots.analysis.landscape import landscape
from kairots.analysis.report import report
from kairots.config.schema import (
    _CATEGORIES,
    _DEFAULTS,
    Experiment,
    _raw_path_value,
    _required_names,
)
from kairots.registry import (
    UnknownFieldError,
    UnknownNameError,
    catalog,
    categories,
    get,
    names,
    suggest,
)
from kairots.runtime.orchestrator import run, same_runs


def _parse_value(*, raw: str, current: Any, annotation: Any = None) -> Any:
    # An optional field (`int | None = None`) takes null, else parses as its type.
    if raw.casefold() in {"null", "none"} and type(None) in get_args(annotation):
        return None
    if current is None:
        kinds = [kind for kind in get_args(annotation) if kind is not type(None)]
        if len(kinds) == 1 and kinds[0] in (bool, int, float):
            current = kinds[0]()
    if isinstance(current, bool):
        return raw.casefold() in {"1", "true", "yes", "on"}
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    # A file's JSON array arrives as a list.
    if isinstance(current, (tuple, list)):
        return tuple(json.loads(raw))
    if isinstance(current, dict):
        return json.loads(raw)
    return raw


def _list(*, arguments: list[str]) -> None:
    """Print every selectable component with its declared constants."""
    parser = argparse.ArgumentParser(
        prog="python -m kairots list", description="List selectable components."
    )
    parser.add_argument("category", nargs="?", help="print only this category")
    parser.add_argument("--task", help="keep components that support this task")
    parsed = parser.parse_args(arguments)
    if parsed.category is not None:
        _category(parser=parser, name=parsed.category)
    for category, components in catalog(task=parsed.task).items():
        if parsed.category not in (None, category):
            continue
        print(category)
        for name, constants in components.items():
            details = ", ".join(
                f"{key}={value}" for key, value in sorted(constants.items())
            )
            print(f"  {name}" + (f"  ({details})" if details else ""))


def _category(*, parser: argparse.ArgumentParser, name: str) -> None:
    if name not in categories():
        hint = suggest(name=name, choices=categories())
        parser.error(
            f"unknown category {name!r}{hint}; choose from {', '.join(categories())}"
        )


def _show(*, arguments: list[str]) -> None:
    """Print one component's config fields with their defaults and allowed values."""
    parser = argparse.ArgumentParser(
        prog="python -m kairots show",
        usage="python -m kairots show [CATEGORY] NAME",
        description="Show a component's config fields, defaults and allowed values.",
    )
    parser.add_argument("name", nargs="+", metavar="[CATEGORY] NAME")
    *category, name = parser.parse_args(arguments).name
    if len(category) > 1:
        parser.error("give one component, with or without its category")
    if category:
        _category(parser=parser, name=category[0])
        homes = category
    else:
        known = {key: names(category=key) for key in categories()}
        homes = [key for key, found in known.items() if name in found]
        if not homes:
            every = {item for found in known.values() for item in found}
            parser.error(
                f"unknown component {name!r}{suggest(name=name, choices=every)}"
            )
    for home in homes:
        try:
            component = get(category=home, name=name)
        except UnknownNameError as error:
            parser.error(str(error))
        if not category:
            print(f"{home} {name}")
        found = settings(component=component)
        if not found:
            print(f"{name} has no config fields")
        for item in found:
            print(
                f"{item.field}: {item.kind} = {item.default}"
                + (f"  (must be {item.allowed})" if item.allowed else "")
            )


def _schema(*, arguments: list[str]) -> None:
    """Print the JSON Schema of config files (kairots.config.json_schema)."""
    from kairots.config.json_schema import build

    parser = argparse.ArgumentParser(
        prog="python -m kairots schema",
        description="Print the JSON Schema that config files can name with $schema.",
    )
    parser.add_argument("--out", type=Path, help="write it to this file instead")
    parsed = parser.parse_args(arguments)
    text = json.dumps(build(), indent=1, ensure_ascii=False) + "\n"
    if parsed.out is None:
        print(text, end="")
    else:
        parsed.out.write_text(text, encoding="utf-8")


def _check(*, arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m kairots check", description="Check repository documentation."
    )
    parser.add_argument("target", choices=("docs",))
    parser.parse_args(arguments)
    errors = check_docs()
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("documentation style passed")
    return 0


def _report(*, arguments: list[str]) -> None:
    """Print a summary table of completed runs and failed run counts."""
    parser = argparse.ArgumentParser(
        prog="python -m kairots report",
        description="Report metrics across completed runs.",
    )
    parser.add_argument("root", nargs="?", default="runs", help="run directory root")
    parser.add_argument(
        "--metrics",
        default="generalization_test_pooled_mse,generalization_test_pooled_mae",
        help="comma-separated metric names to report",
    )
    parsed = parser.parse_args(arguments)
    selected_metrics = [
        item.strip() for item in parsed.metrics.split(",") if item.strip()
    ]
    print(report(root=Path(parsed.root), metrics=selected_metrics))


def _landscape(*, arguments: list[str]) -> None:
    """Compute loss surface and Hessian sharpness for a saved run."""
    parser = argparse.ArgumentParser(
        prog="python -m kairots landscape",
        description="Measure loss landscape and sharpness for a saved run.",
    )
    defaults = LandscapeConfig()
    parser.add_argument("run_dir")
    parser.add_argument("--points", type=int, default=defaults.points)
    parser.add_argument("--span", type=float, default=defaults.span)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--max-windows", type=int, default=defaults.max_windows)
    parser.add_argument(
        "--checkpoint", choices=("final", "best_val"), default=defaults.checkpoint
    )
    parser.add_argument(
        "--phase", choices=("train", "validation", "test"), default=defaults.phase
    )
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument(
        "--dimensions", type=int, choices=(1, 2), default=defaults.dimensions
    )
    parser.add_argument("--iterations", type=int, default=defaults.iterations)
    parser.add_argument("--samples", type=int, default=defaults.samples)
    parsed = parser.parse_args(arguments)
    payload = landscape(
        run_dir=Path(parsed.run_dir),
        config=LandscapeConfig(
            points=parsed.points,
            span=parsed.span,
            seed=parsed.seed,
            max_windows=parsed.max_windows,
            checkpoint=parsed.checkpoint,
            phase=parsed.phase,
            allow_test=parsed.allow_test,
            dimensions=parsed.dimensions,
            iterations=parsed.iterations,
            samples=parsed.samples,
        ),
    )
    print(json.dumps(payload, indent=2))


def experiments(
    *, path: str, arguments: list[str], run: str | None = None, seed: int | None = None
) -> list[tuple[str, Experiment]]:
    """Expand a config file's `sweep` and `seeds` loops into resolved experiments (first stages only)."""
    return [
        (label, _overlay(values=values, arguments=pairs))
        for label, values, pairs, _ in _expand(
            path=path, arguments=arguments, run=run, seed=seed
        )
    ]


def _expand(
    *, path: str, arguments: list[str], run: str | None, seed: int | None
) -> list[tuple[str, dict[str, Any], list[str], list[str]]]:
    """Expand a config file's `sweep` and `seeds` loops into (label, values, arguments, then) runs.

    `sweep` maps dotted fields to equal-length value lists.
    The lists are zipped, so entry i sets every field to its i-th value.
    Each entry is named by the first field's value, or by all its values joined with "_" when the first field repeats.
    A list of such maps runs their product, named by the parts joined with "-".
    A file without `sweep` is one run.
    `run` and `seed` select one entry of each.
    `then` (top level, or a sweep column of maps or nulls) holds dotted overrides for a second stage.
    That stage starts from the first stage's best-validation checkpoint (e.g. FITS fine-tuning on the horizon after backcast training)."""
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if "reasoning" in values:
        raise ValueError(
            f"{path} is a text-reasoning config: python -m kairots reason --config {path}"
        )
    then_default = values.pop("then", None)
    sweep = values.pop("sweep", None) or {}
    seeds = values.pop("seeds", None) or [None]
    axes = []
    for group in [sweep] if isinstance(sweep, dict) and sweep else sweep:
        lengths = {len(column) for column in group.values()}
        if len(lengths) > 1:
            raise ValueError(f"{path} sweep lists differ in length: {sorted(lengths)}")
        rows = list(zip(*group.values(), strict=True))
        whole = len({str(row[0]) for row in rows}) < len(rows)
        axes.append(
            [
                (
                    "_".join(map(str, row)) if whole else str(row[0]),
                    dict(zip(group, row, strict=True)),
                )
                for row in rows
            ]
        )
    runs = {
        "-".join(name for name, _ in entries): {
            field: value for _, fields in entries for field, value in fields.items()
        }
        for entries in product(*axes)
    }
    if len(runs) != prod(len(axis) for axis in axes):
        raise ValueError(f"{path} sweep names its runs twice: {sorted(runs)}")
    if run is not None:
        if run not in runs:
            raise ValueError(f"unknown run {run!r}; choose from {sorted(runs)}")
        runs = {run: runs[run]}
    if seed is not None:
        if seeds != [None] and seed not in seeds:
            raise ValueError(f"seed {seed} is not in {path}'s seeds {seeds}")
        seeds = [seed]
    selected = []
    for name, fields in runs.items():
        then = fields.pop("then", then_default)
        then_pairs = [
            part
            for field, value in (then or {}).items()
            for part in (
                f"--{field}",
                value if isinstance(value, str) else json.dumps(value),
            )
        ]
        pairs: list[str] = []
        for field, value in fields.items():
            pairs += [
                f"--{field}",
                value if isinstance(value, str) else json.dumps(value),
            ]
        for value in seeds:
            extra = [] if value is None else ["--runtime.seed", str(value)]
            label = "/".join(
                part for part in (name, "" if value is None else f"seed{value}") if part
            )
            run_arguments = [*pairs, *extra, *arguments]
            # Resolve both stages now so a bad override fails before training.
            _overlay(values=deepcopy(values), arguments=run_arguments)
            if then is not None:
                _overlay(
                    values=deepcopy(values), arguments=[*run_arguments, *then_pairs]
                )
            selected.append(
                (
                    label,
                    deepcopy(values),
                    run_arguments,
                    then_pairs if then is not None else [],
                )
            )
    return selected


def overlay(*, path: str, arguments: list[str]) -> Experiment:
    """Resolve a single-run config file with `--namespace.field value` overrides."""
    selected = experiments(path=path, arguments=arguments)
    if len(selected) != 1:
        raise ValueError(f"{path} expands to {len(selected)} runs; select one")
    return selected[0][1]


def _overlay(*, values: dict[str, Any], arguments: list[str]) -> Experiment:
    """Apply `--namespace.field value` overrides to config values.

    Component defaults type options without cross-component validation.
    All overrides are applied before the experiment is validated."""
    if len(arguments) % 2:
        raise ValueError("each option needs a value")
    pairs = list(zip(arguments[::2], arguments[1::2]))
    for group in (
        [pair for pair in pairs if pair[0].endswith(".name")],
        [pair for pair in pairs if not pair[0].endswith(".name")],
    ):
        for argument, raw in group:
            if not argument.startswith("--"):
                raise ValueError(f"expected --namespace.field value, got {argument}")
            parts = argument[2:].split(".")
            candidates = [
                ".".join(parts[:length])
                for length in range(1, len(parts))
                if ".".join(parts[:length]) in _CATEGORIES
            ]
            if not candidates:
                unknown = ".".join(parts[:-1]) or parts[0]
                raise ValueError(
                    f"unknown configuration namespace {unknown}"
                    f"{suggest(name=unknown, choices=_CATEGORIES)}"
                )
            namespace = candidates[-1]
            namespace_parts = namespace.split(".")
            parent: dict[str, Any] = values
            for part in namespace_parts:
                # `"combine": "RowConcat"` is short for an object with that name.
                if isinstance(parent.get(part), str):
                    parent[part] = {"name": parent[part]}
                parent = parent.setdefault(part, {})
                if not isinstance(parent, dict):
                    raise ValueError(
                        f"configuration namespace {namespace} must be an object"
                    )
            if parts[-1] == "name" and len(parts) == len(namespace_parts) + 1:
                # A block naming another component is reset; an unnamed block holds
                # fields shared by whichever component the sweep selects.
                if parent.get("name", raw) != raw:
                    parent.clear()
                parent["name"] = raw
                continue
            selected = _required_names(values=values)
            name = _raw_path_value(values=selected, path=namespace + ".name")
            if name is None:
                name = _DEFAULTS[namespace]
            if name is None:
                raise ValueError(f"{namespace}.name must be explicit")
            component = get(
                category=_CATEGORIES[namespace],
                name=name,
            )
            defaults = asdict(component.Config())
            current: Any = {**defaults, **parent}
            for part in parts[len(namespace_parts) : -1]:
                if not isinstance(current.get(part), dict):
                    raise ValueError(
                        f"unknown configuration namespace {'.'.join(parts[:-1])}"
                    )
                current = current[part]
                parent = parent.setdefault(part, {})
            hints = (
                get_type_hints(component.Config)
                if len(parts) == len(namespace_parts) + 1
                else {}
            )
            value = _parse_value(
                raw=raw,
                current=current.get(parts[-1], raw),
                annotation=hints.get(parts[-1]),
            )
            parent[parts[-1]] = value
    return Experiment.from_dict(values=values)


def _reason(*, arguments: list[str]) -> None:
    """Run a text-reasoning config: its `reasoning` block configures `kairots.reasoning.LLM`."""
    from dataclasses import fields

    from kairots.reasoning import LLM

    parser = argparse.ArgumentParser(
        usage="python -m kairots reason --config FILE [--reasoning.field VALUE]"
    )
    parser.add_argument("--config", required=True)
    known, unknown = parser.parse_known_args(arguments)
    values = json.loads(Path(known.config).read_text(encoding="utf-8"))
    if "reasoning" not in values:
        parser.error("a reasoning config has a `reasoning` block")
    defaults = {item.name: item.default for item in fields(LLM.Config)}
    block = values["reasoning"]
    overrides: dict[str, Any] = {}
    for flag, raw in zip(unknown[::2], unknown[1::2], strict=True):
        name = flag.removeprefix("--reasoning.")
        if name == flag:
            parser.error(f"unknown argument {flag}")
        current = block.get(name, defaults.get(name, raw))
        overrides[name] = _parse_value(raw=raw, current=current)
    result = LLM.run(config=LLM.config_from(values=block, overrides=overrides))
    print(json.dumps(result, indent=2))


_COMMANDS = """commands:
  prepare    download and prepare the data only
  list       print the components you can choose
  show       print one component's settings, defaults and limits
  report     print a table of finished runs
  landscape  measure the loss surface of a saved run
  reason     run a text-reasoning config
  schema     print the JSON Schema of config files

`python -m kairots COMMAND --help` explains one command."""


def _plan(*, label: str, experiment: Experiment, then: list[str]) -> str:
    """One `--dry-run` line: what would train on what, and whether it already ran."""
    done = [path for path, completed in same_runs(experiment=experiment) if completed]
    return (
        f"{label}: {experiment.model.name} on {experiment.data.source.name}, "
        f"{experiment.task.name}, {experiment.strategy.name}, "
        f"{experiment.strategy.iterations} iterations, seed {experiment.runtime.seed}"
        + (", then a second stage" if then else "")
        + (f" (already run in {done[-1]})" if done else "")
    )


def main(*, arguments: list[str] | None = None) -> None:
    """The `python -m kairots` command line; `arguments` defaults to `sys.argv[1:]`.

    A script can call it after registering its own components, so `python my_script.py --config FILE` runs them with every CLI feature."""
    argv = list(sys.argv[1:] if arguments is None else arguments)
    if argv[:1] == ["check"]:
        raise SystemExit(_check(arguments=argv[1:]))
    if argv[:1] == ["reason"]:
        _reason(arguments=argv[1:])
        return
    if argv[:1] == ["list"]:
        _list(arguments=argv[1:])
        return
    if argv[:1] == ["show"]:
        _show(arguments=argv[1:])
        return
    if argv[:1] == ["schema"]:
        _schema(arguments=argv[1:])
        return
    if argv[:1] == ["report"]:
        _report(arguments=argv[1:])
        return
    if argv[:1] == ["landscape"]:
        _landscape(arguments=argv[1:])
        return
    prepare_only = argv[:1] == ["prepare"]
    if prepare_only:
        argv.pop(0)
    parser = argparse.ArgumentParser(
        usage="python -m kairots [COMMAND] --config FILE [--namespace.field VALUE ...]",
        description="Without a command, train and evaluate every run in the file.",
        epilog=_COMMANDS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", required=True, help="JSON experiment file")
    parser.add_argument("--run", help="one entry of the file's runs")
    parser.add_argument("--seed", type=int, help="one entry of the file's seeds")
    parser.add_argument(
        "--force",
        action="store_true",
        help="run again when a completed run has the same config (named with -2, -3, ...)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="check the file and print its runs without loading data or training",
    )
    known, unknown = parser.parse_known_args(argv)
    try:
        selected = _expand(
            path=known.config, arguments=unknown, run=known.run, seed=known.seed
        )
    except (
        ValueError,
        FileNotFoundError,
        UnknownNameError,
        UnknownFieldError,
    ) as error:
        parser.error(str(error))
    outputs = []
    for label, values, run_arguments, then in selected:
        experiment = _overlay(values=deepcopy(values), arguments=run_arguments)
        if known.dry_run:
            print(_plan(label=label or known.config, experiment=experiment, then=then))
            continue
        if prepare_only:
            store_type = get(category="data/stores", name=experiment.data.store.name)
            manifest, records = store_type(config=experiment.data.store).prepare(
                experiment=experiment
            )
            output = {**manifest["store"], "clients": len(records)}
        else:
            done = [
                path
                for path, completed in same_runs(experiment=experiment)
                if completed
            ]
            if done and not known.force and not experiment.runtime.resume:
                print(
                    f"skipped {label or known.config}: already run in {done[-1]}"
                    f"{f' (and {len(done) - 1} more)' if len(done) > 1 else ''}; "
                    "--force runs it again",
                    file=sys.stderr,
                )
                outputs.append({"run": label, "skipped": str(done[-1])})
                continue
            result = run(experiment=experiment)
            if then:
                first = result.run_dir
                result = run(
                    experiment=_overlay(
                        values=deepcopy(values),
                        arguments=[
                            *run_arguments,
                            *then,
                            "--initialization.name",
                            "Pretrained",
                            "--initialization.run_dir",
                            str(first),
                            "--initialization.checkpoint",
                            "best_val",
                        ],
                    )
                )
            output = {
                "run_dir": result.run_dir,
                "rounds": result.rounds,
                "wall_seconds": result.wall_seconds,
            }
        outputs.append({"run": label, **output} if label else output)
    if outputs:
        print(json.dumps(outputs[0] if len(outputs) == 1 else outputs, indent=2))


if __name__ == "__main__":
    main()
