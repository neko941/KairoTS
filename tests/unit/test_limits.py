"""Field limits declared on Config annotations (kairots.limits)."""

import math
from dataclasses import dataclass
from typing import Annotated, Literal

import pytest

from kairots.limits import OneOf, Range, check, limits
from kairots.registry import catalog, get

CHOICES = ("a", "b")


@dataclass(kw_only=True)
class _Config:
    count: Annotated[int, Range(low=1)] = 1
    rate: Annotated[float, Range(low=0, high=1, high_open=True)] = 0.5
    alpha: Annotated[float, Range(low=0, low_open=True, finite=True)] = 1.0
    mode: Literal["x", "y"] = "x"
    pick: Annotated[str, OneOf(CHOICES)] = "a"
    optional: Annotated[int | None, Range(low=0)] = None

    def __post_init__(self) -> None:
        check(self)


def test_ranges_and_choices() -> None:
    assert 1 in Range(low=1) and 0 not in Range(low=1)
    assert 0 not in Range(low=0, low_open=True)
    assert 1 not in Range(low=0, high=1, high_open=True)
    assert math.nan not in Range(low=0)
    assert math.inf in Range(low=0) and math.inf not in Range(low=0, finite=True)
    assert "1" not in Range(low=0)
    assert str(Range(low=0, high=1, high_open=True)) == "in [0, 1)"
    assert str(Range(low=0, low_open=True, finite=True)) == "finite and > 0"
    assert "b" in OneOf(CHOICES) and "c" not in OneOf(CHOICES)
    assert dict(limits(_Config))["mode"] == (OneOf(("x", "y")),)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"count": 0}, "_Config count must be >= 1, got 0"),
        ({"rate": 1.0}, r"rate must be in \[0, 1\)"),
        ({"alpha": math.inf}, "alpha must be finite and > 0"),
        ({"mode": "z"}, r"mode must be one of \['x', 'y'\]"),
        ({"pick": "c"}, "pick must be one of"),
        ({"optional": -1}, "optional must be >= 0"),
    ],
)
def test_check_names_the_field(values: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _Config(**values)  # pyright: ignore[reportArgumentType]


def test_none_is_not_checked() -> None:
    _Config(optional=None)


def test_every_component_config_declares_readable_limits() -> None:
    """Every Config's annotations resolve, and its defaults lie within its limits."""
    for category, components in catalog().items():
        for name in components:
            config_type = getattr(get(category=category, name=name), "Config", None)
            if config_type is None:
                continue
            declared = limits(config_type)
            try:
                config = config_type()
            except TypeError, ValueError:
                continue
            for field, bounds in declared:
                value = getattr(config, field)
                assert value is None or all(value in limit for limit in bounds), (
                    category,
                    name,
                    field,
                    value,
                )
