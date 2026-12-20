"""Field limits that a component's `Config` declares on its annotations, checked in one place.

A field states its limits next to its type:
`overlap: Annotated[float, Range(low=0, high=1)] = 1.0`, `activation: Annotated[str, OneOf(ACTIVATIONS)] = "gelu"`.
A `Literal[...]` type states its choices the same way.
`check(config)` raises `ValueError` for the first field outside its limits; a `__post_init__` calls it.
A field set to `None` is not checked, so an optional field keeps its limits for real values.
Checks that relate several fields stay in `__post_init__` as plain code."""

import functools
import math
from collections.abc import Iterable
from dataclasses import dataclass, fields, is_dataclass
from types import NoneType, UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints


@dataclass(frozen=True)
class Range:
    """Numbers from `low` to `high`; an open end excludes its bound, and NaN is never inside.

    `finite` also rules out infinities, for a value that a bound alone would let through."""

    low: float | None = None
    high: float | None = None
    low_open: bool = False
    high_open: bool = False
    finite: bool = False

    def __contains__(self, value: object) -> bool:  # positional: the `in` operator.
        if not isinstance(value, (int, float)):
            return False
        if self.finite and not math.isfinite(value):
            return False
        above = self.low is None or (
            value > self.low if self.low_open else value >= self.low
        )
        below = self.high is None or (
            value < self.high if self.high_open else value <= self.high
        )
        # NaN compares false with everything; reject it with a bound present.
        return (
            above
            and below
            and (value == value or (self.low is None and self.high is None))
        )

    def __str__(self) -> str:
        # A bound written 1.0 reads as 1, so one limit has one spelling.
        low, high = (
            None if bound is None else f"{bound:g}" for bound in (self.low, self.high)
        )
        if self.high is None and self.low is None:
            text = "a number"
        elif self.high is None:
            text = f"{'>' if self.low_open else '>='} {low}"
        elif self.low is None:
            text = f"{'<' if self.high_open else '<='} {high}"
        else:
            text = (
                f"in {'(' if self.low_open else '['}{low}, "
                f"{high}{')' if self.high_open else ']'}"
            )
        return f"finite and {text}" if self.finite else text


class OneOf:
    """One of `choices` (a tuple, list, or the keys of a mapping)."""

    __slots__ = ("choices",)

    def __init__(self, choices: Iterable[Any]) -> None:  # positional: OneOf(CHOICES).
        self.choices = tuple(choices)

    def __contains__(self, value: object) -> bool:  # positional: the `in` operator.
        return value in self.choices

    def __eq__(self, other: object) -> bool:  # positional: the `==` operator.
        return isinstance(other, OneOf) and other.choices == self.choices

    def __hash__(self) -> int:
        return hash(self.choices)

    def __repr__(self) -> str:
        return f"OneOf({self.choices!r})"

    def __str__(self) -> str:
        return f"one of {list(self.choices)}"


def _choices(*, annotation: Any) -> tuple[Any, ...] | None:
    """The values of a `Literal` type, also inside `X | None`."""
    if get_origin(annotation) is Literal:
        return get_args(annotation)
    if get_origin(annotation) in (Union, UnionType):
        members = [arg for arg in get_args(annotation) if arg is not NoneType]
        if len(members) == 1:
            return _choices(annotation=members[0])
    return None


@functools.cache
def limits(  # positional: functools.cache key, as limits(type(config)).
    config_type: type,
) -> tuple[tuple[str, tuple[Range | OneOf, ...]], ...]:
    """Each field of a `Config` class with its declared limits, in field order."""
    if not is_dataclass(config_type):
        return ()
    hints = get_type_hints(config_type, include_extras=True)
    found: list[tuple[str, tuple[Range | OneOf, ...]]] = []
    for item in fields(config_type):
        annotation = hints[item.name]
        declared: list[Range | OneOf] = []
        if get_origin(annotation) is Annotated:
            annotation, *extras = get_args(annotation)
            declared += [extra for extra in extras if isinstance(extra, (Range, OneOf))]
        choices = _choices(annotation=annotation)
        if choices is not None:
            declared.append(OneOf(choices))
        if declared:
            found.append((item.name, tuple(declared)))
    return tuple(found)


def check(config: Any) -> None:  # positional: check(self) in every __post_init__.
    """Raise `ValueError` for the first field of `config` outside its declared limits."""
    owner = type(config).__qualname__.removesuffix(".Config")
    for name, declared in limits(type(config)):
        value = getattr(config, name)
        if value is None:
            continue
        for limit in declared:
            if value not in limit:
                raise ValueError(f"{owner} {name} must be {limit}, got {value!r}")
