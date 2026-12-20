"""A JSON Schema for experiment config files, generated from the registry.

Each config section (`model`, `data.split`, ...) is checked against the component its `name` selects:
its field names, JSON types, defaults and declared limits (`kairots.limits`).
An editor that reads JSON Schema completes and flags fields as the file is written; a file points to it with `"$schema"`.
The schema checks single fields; rules that relate several fields, and `REQUIRES`, are still checked when the config loads.
`python -m kairots schema` prints it, and the docs build publishes it as `kairots.schema.json`."""

import math
import types
from dataclasses import MISSING, fields, is_dataclass
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints

from kairots.config.schema import _CATEGORIES
from kairots.limits import OneOf, Range, limits
from kairots.registry import get, names

URL = "https://neko941.github.io/KairoTS/kairots.schema.json"
_SCALARS = {bool: "boolean", int: "integer", float: "number", str: "string"}
# Keys a config file holds besides the experiment (`python -m kairots` reads them).
_FILE_KEYS = {
    "$schema": {"type": "string"},
    "sweep": {"type": ["object", "array"]},
    "seeds": {"type": "array"},
    "then": {"type": ["object", "null"]},
    "groups": {"type": "array", "items": {"type": "object"}},
    "clients": {"type": "array", "items": {"type": "integer"}},
    "reproduces": {"type": ["object", "null"]},
    # A text-reasoning config (`python -m kairots reason`).
    "reasoning": {"type": "object"},
}


def _json(value: Any) -> bool:  # positional: a recursive predicate.
    """Whether a default can be written as JSON as it is."""
    if isinstance(value, float):
        return math.isfinite(value)
    if value is None or isinstance(value, (bool, int, str)):
        return True
    if isinstance(value, (tuple, list)):
        return all(_json(item) for item in value)
    return False


def _type(*, annotation: Any) -> dict[str, Any]:
    """The JSON type of an annotation; `{}` (anything) where JSON has no single type."""
    origin = get_origin(annotation)
    if origin is Annotated:
        return _type(annotation=get_args(annotation)[0])
    if origin is Literal:
        values = get_args(annotation)
        return {"enum": list(values)} if all(_json(item) for item in values) else {}
    if origin in (Union, types.UnionType):
        parts = [_type(annotation=member) for member in get_args(annotation)]
        if any(not part for part in parts):
            return {}
        return {"anyOf": parts}
    if annotation is type(None):
        return {"type": "null"}
    if annotation in _SCALARS:
        return {"type": _SCALARS[annotation]}
    if annotation in (tuple, list) or origin in (tuple, list):
        return {"type": "array"}
    if annotation is dict or origin is dict:
        return {"type": "object"}
    return {}


def _limited(*, schema: dict[str, Any], declared: tuple[Range | OneOf, ...]) -> None:
    """Add a field's limits as JSON Schema keywords; `null` stays allowed when the type allows it."""
    for limit in declared:
        if isinstance(limit, OneOf):
            if all(_json(item) for item in limit.choices):
                schema["enum"] = [
                    *limit.choices,
                    *([None] if _nullable(schema) else []),
                ]
            continue
        if limit.low is not None:
            schema["exclusiveMinimum" if limit.low_open else "minimum"] = limit.low
        if limit.high is not None:
            schema["exclusiveMaximum" if limit.high_open else "maximum"] = limit.high
        schema["description"] = f"must be {limit}"


def _nullable(schema: dict[str, Any]) -> bool:  # positional: a schema predicate.
    return {"type": "null"} in schema.get("anyOf", ())


def component(*, config_type: Any) -> dict[str, Any]:
    """The schema of one component's config: its fields, typed, with defaults and limits."""
    properties: dict[str, Any] = {"name": {"type": "string"}}
    if not is_dataclass(config_type):
        return {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
        }
    hints = get_type_hints(config_type, include_extras=True)
    declared = dict(limits(config_type))
    for item in fields(config_type):
        if not item.init or item.name == "name":
            continue
        schema = _type(annotation=hints[item.name])
        if item.name in declared:
            _limited(schema=schema, declared=declared[item.name])
        if item.default is not MISSING and _json(item.default):
            default = item.default
            schema["default"] = list(default) if isinstance(default, tuple) else default
        properties[item.name] = schema
    return {"type": "object", "properties": properties, "additionalProperties": False}


def _section(*, category: str) -> dict[str, Any]:
    """A config section: `name` picks the component whose schema the rest must meet."""
    listed = names(category=category)
    return {
        "type": "object",
        "properties": {"name": {"enum": list(listed)}},
        "allOf": [
            {
                "if": {"properties": {"name": {"const": name}}, "required": ["name"]},
                "then": {"$ref": f"#/$defs/{category.replace('/', '~1')}/{name}"},
            }
            for name in listed
        ],
    }


def build() -> dict[str, Any]:
    """The whole schema: one section per config namespace, one definition per component."""
    definitions: dict[str, Any] = {}
    sections: dict[str, Any] = {}
    for namespace, category in _CATEGORIES.items():
        if category not in definitions:
            definitions[category] = {
                name: component(
                    config_type=getattr(
                        get(category=category, name=name), "Config", None
                    )
                )
                for name in names(category=category)
            }
        sections[namespace] = _section(category=category)
    # Nested sections (`data.split`, `learner.optimizer`) sit inside their parent's object.
    tree: dict[str, Any] = {}
    for namespace in sorted(sections, key=lambda dotted: dotted.count(".")):
        parent, _, leaf = namespace.rpartition(".")
        holder = tree
        for part in parent.split(".") if parent else ():
            holder = holder.setdefault(part, {"type": "object", "properties": {}})[
                "properties"
            ]
        holder[leaf] = {**holder.get(leaf, {}), **sections[namespace]}
    # A nested section's own field (the parent component's `combine`, `optimizer`)
    # is checked by its section, not by the parent component's field type.
    for namespace in _CATEGORIES:
        parent, _, leaf = namespace.rpartition(".")
        if parent in _CATEGORIES:
            for schema in definitions[_CATEGORIES[parent]].values():
                if leaf in schema["properties"]:
                    schema["properties"][leaf] = {}
    # `combine` may name its component alone ("RowConcat").
    source = tree["data"]["properties"]["source"]["properties"]
    source["combine"] = {
        "anyOf": [
            {"enum": list(names(category=_CATEGORIES["data.source.combine"]))},
            source["combine"],
        ]
    }
    tree["data"] = {**tree["data"], "type": "object", "additionalProperties": False}
    tree["client_model"] = sections["model"]
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": URL,
        "title": "KairoTS experiment config",
        "type": "object",
        "properties": {**tree, **_FILE_KEYS},
        "additionalProperties": False,
        "$defs": definitions,
    }
