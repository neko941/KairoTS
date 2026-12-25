"""Component facts read from the source text, shared by the catalogue and the component pages.

Nothing here imports a component except `settings`, so listing needs no torch.
Every value comes from the module docstring, the class constants, the nested `Config` or `configs/`.
`settings` reads a live `Config` class and also prints `python -m kairots show`, so both always agree."""

from __future__ import annotations

import ast
import functools
import json
import re
from collections.abc import Iterator
from dataclasses import MISSING, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, get_args, get_type_hints

from kairots._docs import header
from kairots.limits import OneOf, Range, limits
from kairots.registry import PACKAGE_ROOT, info, module, names

# Config fields every model shares; pages collapse them under the model's own settings.
SHARED = frozenset(
    {
        "name",
        "head",
        "input_length",
        "output_length",
        "input_channels",
        "output_channels",
        "num_classes",
        "seed",
    }
)
# The config path that selects each category; metrics are listed by phase instead.
SELECT_PATH = {
    "models": "model",
    "strategies": "strategy",
    "tasks": "task",
    "training": "training",
    "data/sources": "data.source",
    "data/splits": "data.split",
    "data/partitions": "data.partition",
    "data/combined": "data.source.combine",
    "data/views": "data.view",
    "data/stores": "data.store",
    "augmentations": "data.augmentation",
    "scalers": "data.scaler",
    "initializers": "initialization",
    "learners": "learner",
    "optimizers": "learner.optimizer",
    "schedulers": "scheduler",
    "evaluation": "evaluation",
    "runtime/executors": "runtime",
}


@dataclass(frozen=True, kw_only=True)
class Setting:
    """One `Config` field as `python -m kairots show` prints it."""

    field: str
    kind: str
    default: str
    allowed: str


@dataclass(frozen=True, kw_only=True)
class Facts:
    """What one component's source file and `configs/` say about it."""

    name: str
    category: str
    module: str
    source_path: str
    summary: str
    body: str
    header: tuple[tuple[str, str], ...]
    constants: dict[str, Any]
    # Paths of the configs that select it.
    configs: tuple[str, ...]
    year: int | None

    def field(self, *, key: str) -> str:
        """One header or extra field, or an empty string when absent or `none`."""
        value = dict(self.header).get(key, "")
        return "" if value == "none" else value

    @property
    def codes(self) -> list[str]:
        """Every official repository, in the order the header lists them."""
        return [
            value for key, value in self.header if key == "Code" and value != "none"
        ]


def source_file(*, category: str, name: str) -> Path:
    """The file that defines a component."""
    dotted = PACKAGE_ROOT / Path(*module(category=category, name=name).split(".")[1:])
    return (
        dotted.with_suffix(".py")
        if dotted.with_suffix(".py").is_file()
        else dotted / "__init__.py"
    )


def parsed(*, category: str, name: str) -> tuple[ast.Module, ast.ClassDef]:
    """A component's module and class; abstract families, which the registry skips, are read by file name."""
    try:
        path = source_file(category=category, name=name)
    except KeyError:
        path = PACKAGE_ROOT / category / f"{name}.py"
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
                assigned = (
                    item.targets
                    if isinstance(item, ast.Assign)
                    else [item.target]
                    if isinstance(item, ast.AnnAssign) and item.value is not None
                    else []
                )
                if any(isinstance(t, ast.Name) and t.id == value.id for t in assigned):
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
        path = PACKAGE_ROOT / directory / f"{name}.py"
        if path.is_file():
            break
    else:
        return False
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    node = next(
        (
            item
            for item in tree.body
            if isinstance(item, ast.ClassDef) and item.name == name
        ),
        None,
    )
    if node is None:
        return False
    bases = [base.id for base in node.bases if isinstance(base, ast.Name)]
    return family in bases or any(
        inherits(name=base, family=family) for base in bases if base != "Model"
    )


def year(*, fields: dict[str, str]) -> int | None:
    venue = re.search(r", (\d{4})$", fields.get("Venue", ""))
    if venue:
        return int(venue.group(1))
    arxiv = re.match(r"arXiv:(\d{2})\d{2}\.", fields.get("Preprint", ""))
    return 2000 + int(arxiv.group(1)) if arxiv else None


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

    def chains(*, item: ast.ClassDef) -> list[str]:
        out = []
        for base in item.bases:
            name = ast.unparse(base)
            if name == "Strategy":
                continue
            sub = chains(item=parsed(category="strategies", name=name)[1])
            out += [f"{chain} > {name}" for chain in sub] if sub else [name]
        return out

    branches = [chain.removeprefix("Traditional > ") for chain in chains(item=node)]
    path = ", ".join(branches)
    # A plain trunk says nothing about a non-federated group, so the group names it.
    if path in {"Traditional", "NonFederated"} and group not in {
        "Federated",
        "Personalized",
    }:
        return group
    return path


def settings(*, component: type) -> tuple[Setting, ...]:
    """Every selectable field of a component's `Config`, inherited ones included, without `name`."""
    config_type = getattr(component, "Config", None)
    if not isinstance(config_type, type) or not is_dataclass(config_type):
        return ()
    declared = dict(limits(config_type))
    hints = get_type_hints(config_type)
    found = []
    for item in fields(config_type):
        if not item.init or item.name == "name":
            continue
        default = (
            repr(item.default)
            if item.default is not MISSING
            else "required"
            if item.default_factory is MISSING
            else repr(item.default_factory())
        )
        hint = hints[item.name]
        # A Literal's choices are printed as its allowed values.
        kind = (
            type(get_args(hint)[0]).__name__
            if getattr(hint, "__origin__", None) is Literal
            else hint.__name__
            if isinstance(hint, type)
            else str(hint).replace("typing.", "")
        )
        found.append(
            Setting(
                field=item.name,
                kind=kind,
                default=default,
                allowed="; ".join(str(limit) for limit in declared.get(item.name, ())),
            )
        )
    return tuple(found)


def _leaves(
    *, value: object, path: tuple[str, ...] = ()
) -> Iterator[tuple[str, object]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(value=item, path=(*path, key))
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(value=item, path=(*path, "[]"))
    else:
        yield "/".join(path), value


@functools.cache
def config_uses(*, root: Path) -> dict[tuple[str, str], tuple[str, ...]]:
    """The configs that select each (category, name): a model also as a sweep value, a metric by phase."""
    category_of = {
        path.replace(".", "/") + "/name": category
        for category, path in SELECT_PATH.items()
    }
    found: dict[tuple[str, str], set[str]] = {}
    for path in sorted((root / "configs").rglob("*.json")):
        for where, value in _leaves(value=json.loads(path.read_text(encoding="utf-8"))):
            category = (
                "models"
                if re.fullmatch(r"sweep(/\[\])?/model\.name/\[\]", where)
                else "metrics"
                if re.fullmatch(
                    r"evaluation/(metrics/\w+/\[\]|selection_metric)", where
                )
                else category_of.get(where)
            )
            if category and isinstance(value, str):
                found.setdefault((category, value), set()).add(
                    path.relative_to(root).as_posix()
                )
    return {key: tuple(sorted(paths)) for key, paths in found.items()}


def component_facts(*, category: str, name: str, root: Path) -> Facts:
    """Every fact a component page or index row needs, without importing the component."""
    tree, _ = parsed(category=category, name=name)
    docstring = ast.get_docstring(tree) or ""
    pairs = tuple(header(docstring=docstring))
    # The body is what follows the summary and, when there is one, the header block.
    _, _, rest = docstring.partition("\n\n")
    if pairs:
        _, _, rest = rest.partition("\n\n")
    return Facts(
        name=name,
        category=category,
        module=module(category=category, name=name),
        source_path=source_file(category=category, name=name)
        .relative_to(PACKAGE_ROOT.parents[1])
        .as_posix(),
        summary=docstring.split("\n", 1)[0],
        body=rest.strip(),
        header=pairs,
        constants=info(category=category, name=name),
        configs=config_uses(root=root).get((category, name), ()),
        year=year(fields={key: value for key, value in pairs if key != "Code"}),
    )


def category_facts(*, category: str, root: Path) -> list[Facts]:
    """The facts of every component of a category, by name."""
    return [
        component_facts(category=category, name=name, root=root)
        for name in names(category=category)
    ]
