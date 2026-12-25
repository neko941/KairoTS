"""AST-only lazy component discovery.

Components come from three places, all selectable by name in the same way:

1. Files inside the package (`kairots/models/Linear.py`), read with `ast`.
2. Entry points of installed packages, one group per category (`kairots.models`, `kairots.data.sources`, ...), read with `ast` too, so listing imports nothing.
3. Classes passed to `register` at run time, such as a model defined in a script.

A name is defined once; a clash between these places is an error."""

from __future__ import annotations

import ast
import difflib
import functools
import importlib
import importlib.metadata
import importlib.util
from collections.abc import Callable, Iterable
from pathlib import Path
from types import ModuleType
from typing import Any, overload

PACKAGE_ROOT = Path(__file__).parent
ENTRY_POINT_PREFIX = "kairots."
# Constant values a class may declare at run time, the same kinds `ast.literal_eval` reads.
_LITERAL = (str, bytes, int, float, complex, bool, type(None), tuple, list, dict, set)
_HEADS = {
    "Forecasting": "forecasting",
    "Classification": "classification",
    "Quantile": "quantile",
    "Gaussian": "gaussian",
    "Imputation": "imputation",
    "Samples": "samples",
    "Control": "control",
    "Generation": "generation",
}
# category -> name -> class, for classes registered at run time.
_REGISTERED: dict[str, dict[str, type]] = {}


def _constants(*, node: ast.ClassDef) -> dict[str, Any]:
    """Read a class's literal UPPER_CASE constants (TASKS, NEEDS, ...) via AST."""
    found: dict[str, Any] = {}
    for statement in node.body:
        if not isinstance(statement, ast.Assign):
            continue
        for target in statement.targets:
            if isinstance(target, ast.Name) and target.id.isupper():
                try:
                    found[target.id] = ast.literal_eval(statement.value)
                except ValueError:
                    continue
    return found


@functools.cache
def _model_tasks() -> dict[str, str]:
    tasks: dict[str, str] = {}
    directory = PACKAGE_ROOT / "tasks"
    for path in sorted(directory.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        selected = next(
            (
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == path.stem
            ),
            None,
        )
        if selected is not None:
            head = _constants(node=selected).get("HEAD")
            if isinstance(head, str):
                tasks[path.stem] = head
    return tasks


def _tasks_from_methods(*, methods: set[str]) -> tuple[str, ...]:
    """Tasks whose head method (`forecasting`, ...) a model defines in its own body."""
    return tuple(
        task for task, head in _model_tasks().items() if _HEADS.get(head) in methods
    )


def _class_constants(
    *, category: str, node: ast.ClassDef | None = None, component: type | None = None
) -> dict[str, Any]:
    """A class's own constants, with `TASKS` inferred for a direct `Model` subclass.

    Only the class body counts, not inherited values, for a file and a live class alike."""
    if node is not None:
        constants = _constants(node=node)
        bases = {base.id for base in node.bases if isinstance(base, ast.Name)}
        methods = {
            statement.name
            for statement in node.body
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        # `classification = forecasting` defines a head method under a second name.
        methods |= {
            target.id
            for statement in node.body
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Name)
            and statement.value.id in methods
            for target in statement.targets
            if isinstance(target, ast.Name)
        }
    elif component is not None:
        constants = {
            key: value
            for key, value in vars(component).items()
            if key.isupper() and isinstance(value, _LITERAL)
        }
        bases = {base.__name__ for base in component.__bases__}
        methods = {key for key, value in vars(component).items() if callable(value)}
    else:
        raise TypeError("pass node or component")
    if category == "models" and "TASKS" not in constants and "Model" in bases:
        constants["TASKS"] = _tasks_from_methods(methods=methods)
    return constants


class UnknownNameError(KeyError):
    """A category or component name that does not exist; it prints as plain text."""

    def __str__(self) -> str:
        return str(self.args[0])


class UnknownFieldError(TypeError):
    """A config key that its block or component does not have."""


def suggest(*, name: str, choices: Iterable[str]) -> str:
    """` (did you mean ...?)` for a misspelled name, or nothing when none is close."""
    spelled = {choice.casefold(): choice for choice in choices}
    close = difflib.get_close_matches(name.casefold(), spelled, n=3)
    return f" (did you mean {', '.join(spelled[item] for item in close)}?)" * bool(
        close
    )


def _unknown(*, category: str, name: str) -> UnknownNameError:
    hint = suggest(name=name, choices=_components(category=category))
    return UnknownNameError(
        f"unknown {category} component {name!r}{hint}; "
        f"`python -m kairots list {category}` prints them all"
    )


def _category(*, category: str) -> None:
    if not (PACKAGE_ROOT / category).is_dir():
        raise UnknownNameError(f"unknown component category {category!r}")


@functools.cache
def _builtin(*, category: str) -> dict[str, tuple[str, dict[str, Any]]]:
    """Components defined by files inside the package: name -> (module, constants)."""
    _category(category=category)
    directory = PACKAGE_ROOT / category
    if not directory.is_dir():
        raise UnknownNameError(f"unknown component category {category!r}")
    found: dict[str, tuple[str, dict[str, Any]]] = {}
    for path in sorted(directory.rglob("*.py")):
        if path.name.startswith("_") and path.name != "__init__.py":
            continue
        if path.stem in {"base", "contracts"}:
            continue
        if category == "models" and not (
            path.parent == directory
            and path.name != "__init__.py"
            or path.name == "__init__.py"
            and path.parent != directory
        ):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        module_parts = path.relative_to(PACKAGE_ROOT).with_suffix("").parts
        if module_parts[-1] == "__init__":
            module_parts = module_parts[:-1]
            component_name = module_parts[-1]
        else:
            component_name = path.stem
        selected = next(
            (
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == component_name
            ),
            None,
        )
        if selected is None:
            continue
        constants = _class_constants(category=category, node=selected)
        if constants.get("ABSTRACT") is True:
            continue
        module_name = "kairots." + ".".join(module_parts)
        if component_name in found:
            raise ValueError(
                f"{category} component {component_name!r} is defined twice: "
                f"{found[component_name][0]} and {module_name}"
            )
        found[component_name] = (module_name, constants)
    return found


def entry_point_group(*, category: str) -> str:
    """The entry-point group an installed package uses for a category (`kairots.data.sources`)."""
    return ENTRY_POINT_PREFIX + category.replace("/", ".")


def _source_class(*, module_name: str, name: str) -> ast.ClassDef | None:
    """Find a class in a module's source without importing the module itself.

    Finding a submodule imports its parent packages, as Python always does.
    None means the module has no readable source (a compiled module)."""
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        raise ModuleNotFoundError(
            f"entry point module {module_name!r} is not installed"
        )
    if spec.origin is None or not spec.origin.endswith(".py"):
        return None
    path = Path(spec.origin)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == name
        ),
        None,
    )
    if node is None:
        raise ValueError(f"{module_name} defines no top-level class {name!r}")
    return node


@functools.cache
def _installed(*, category: str) -> dict[str, tuple[str, dict[str, Any]]]:
    """Components that installed packages declare as entry points: name -> (module, constants).

    An entry point is `Name = "package.module:Name"`; its name and class name are the same."""
    _category(category=category)
    found: dict[str, tuple[str, dict[str, Any]]] = {}
    group = entry_point_group(category=category)
    for entry in importlib.metadata.entry_points(group=group):
        module_name, _, attribute = entry.value.partition(":")
        module_name, attribute = module_name.strip(), attribute.strip()
        where = f"entry point {entry.name!r} in group {group!r}"
        if attribute != entry.name:
            raise ValueError(
                f"{where} must name its class the same as the entry point: "
                f'{entry.name} = "{module_name}:{entry.name}", got {entry.value!r}'
            )
        if entry.name in found and found[entry.name][0] != module_name:
            raise ValueError(
                f"{category} component {entry.name!r} is defined twice: "
                f"{found[entry.name][0]} and {module_name}"
            )
        node = _source_class(module_name=module_name, name=attribute)
        if node is not None:
            constants = _class_constants(category=category, node=node)
        else:
            # No readable source (a compiled module): import it to read the class.
            component = getattr(importlib.import_module(module_name), attribute)
            constants = _class_constants(category=category, component=component)
        if constants.get("ABSTRACT") is True:
            continue
        found[entry.name] = (module_name, constants)
    return found


def _components(*, category: str) -> dict[str, tuple[str, dict[str, Any]]]:
    """Every selectable component of a category: name -> (module, constants)."""
    found = dict(_builtin(category=category))
    for name, entry in _installed(category=category).items():
        if name in found:
            raise ValueError(
                f"{category} component {name!r} is defined twice: "
                f"{found[name][0]} and {entry[0]} (an installed entry point)"
            )
        found[name] = entry
    for name, component in _REGISTERED.get(category, {}).items():
        found[name] = (
            component.__module__,
            _class_constants(category=category, component=component),
        )
    return found


def _same_class(*, first: type, second: type) -> bool:
    """True when both are one class, or one class defined again (a re-run script or cell)."""
    return first is second or (
        first.__module__ == second.__module__
        and first.__qualname__ == second.__qualname__
    )


@overload
def register[T: type](*, category: str, component: T) -> T: ...


@overload
def register[T: type](*, category: str) -> Callable[[T], T]: ...


def register[T: type](
    *, category: str, component: T | None = None
) -> T | Callable[[T], T]:
    """Make a class defined outside the package selectable by its class name.

    `register(category="models", component=MyModel)` registers at once.
    `@register(category="models")` above a class does the same as a decorator.
    The class follows the same contract as a built-in component of its category, with a nested `Config` whose `name` defaults to the class name.
    Registered classes travel to Ray workers with the run."""

    def add(component: T) -> T:  # positional: called as a decorator
        _category(category=category)
        if not isinstance(component, type):
            raise TypeError(f"register needs a class, got {component!r}")
        name = component.__name__
        if name in _builtin(category=category) or name in _installed(category=category):
            raise ValueError(
                f"{category} component {name!r} already exists in "
                f"{_components(category=category)[name][0]}; give the class another name"
            )
        current = _REGISTERED.get(category, {}).get(name)
        if current is not None and not _same_class(first=current, second=component):
            raise ValueError(
                f"{category} component {name!r} is already registered from "
                f"{current.__module__}.{current.__qualname__}"
            )
        constants = _class_constants(category=category, component=component)
        if constants.get("ABSTRACT") is True:
            raise ValueError(f"{category} {name!r} declares ABSTRACT = True")
        _REGISTERED.setdefault(category, {})[name] = component
        return component

    if component is None:
        return add
    return add(component)


def unregister(*, category: str, name: str) -> None:
    """Remove a class added with `register`; built-in and installed ones stay."""
    if name not in _REGISTERED.get(category, {}):
        raise KeyError(f"{category} component {name!r} was not registered")
    del _REGISTERED[category][name]


def registered() -> dict[str, dict[str, type]]:
    """The classes added with `register`, by category, to hand to another process."""
    return {category: dict(classes) for category, classes in _REGISTERED.items()}


def restore(*, classes: dict[str, dict[str, type]]) -> None:
    """Register classes taken from `registered()` in another process (a Ray worker)."""
    for category, components in classes.items():
        for component in components.values():
            register(category=category, component=component)


def names(*, category: str, task: str | None = None) -> tuple[str, ...]:
    """List selectable components without importing them; `task` keeps compatible ones.

    A component without a `TASKS` constant works with every task."""
    return tuple(
        name
        for name, (_, constants) in sorted(_components(category=category).items())
        if task is None or task in constants.get("TASKS", (task,))
    )


def info(*, category: str, name: str) -> dict[str, Any]:
    """Return a component's declared constants (TASKS, NEEDS, DIRECTION, ...)."""
    if name not in _components(category=category):
        raise _unknown(category=category, name=name)
    return _components(category=category)[name][1]


def module(*, category: str, name: str) -> str:
    """Return the dotted module that defines a component, without importing it."""
    if name not in _components(category=category):
        raise _unknown(category=category, name=name)
    return _components(category=category)[name][0]


def require(
    *,
    category: str,
    name: str,
    task: str,
    phase: str | None = None,
    role: str | None = None,
) -> None:
    """Fail before a run when a component's TASKS or PHASES exclude this use."""
    constants = info(category=category, name=name)
    if role is not None and role not in constants.get("ROLES", ()):
        raise ValueError(f"{category} {name!r} does not support the {role!r} role")
    tasks = constants.get("TASKS")
    if tasks is not None and task not in tasks:
        raise ValueError(
            f"{category} {name!r} does not support task {task!r}; it supports {tasks}"
        )
    phases = constants.get("PHASES")
    if phase is not None and phases is not None and phase not in phases:
        raise ValueError(
            f"{category} {name!r} cannot be selected for the {phase} phase; "
            f"it allows {phases}"
        )


def named(*, component: type, names: tuple[str, ...]) -> bool:
    """Whether a component class, or a family class it inherits, is among `names`."""
    return any(cls.__name__ in names for cls in component.__mro__)


def compatible(
    *,
    model: str | None = None,
    strategy: str | None = None,
    source: str | None = None,
    combine: str | None = None,
    initializer: str | None = None,
    past: bool = False,
    calendar: bool = False,
    client_model: bool = False,
) -> str | None:
    """Why the named components cannot run together, or None when they can.

    The config loader and the component pages both read these rules.
    A rule is skipped when a component it needs is not given; `TASKS` are checked by `require`."""
    chosen = info(category="models", name=model) if model is not None else {}
    federation = info(category="strategies", name=strategy) if strategy else {}
    if model is not None:
        # On an irregular source NaN marks an unobserved value; a model that does not
        # read masks would train on NaN.
        if (
            source is not None
            and not chosen.get("MASKS")
            and named(
                component=get(category="data/sources", name=source),
                names=("Irregular",),
            )
        ):
            return (
                f"model {model!r} does not read masks; "
                f"{source!r} is irregular, pick a model that "
                "declares MASKS"
            )
        # A target-only model would silently ignore requested covariates.
        if (past or calendar) and not chosen.get("COVARIATES"):
            return (
                f"model {model!r} takes no covariates; drop task "
                "target_channels/calendar or pick a model that declares COVARIATES"
            )
        # Past covariates need a model that reads them, not only calendar marks.
        if past and "past" not in chosen.get("COVARIATES", ()):
            return f"model {model!r} reads no past covariates"
        # A model whose state cannot be averaged (a serialized tree ensemble) names
        # the strategies that never average it.
        strategies = chosen.get("STRATEGIES")
        if (
            strategy is not None
            and strategies is not None
            and strategy not in strategies
        ):
            return f"model {model!r} supports strategies {strategies}, not {strategy!r}"
        # A strategy tied to a model's structure (SplitNN's party blocks) names the
        # models, or a family class they inherit (`Sliceable`).
        models = federation.get("MODELS")
        if models is not None and not named(
            component=get(category="models", name=model), names=models
        ):
            return f"strategy {strategy!r} supports models {models}, not {model!r}"
    # Combining changes a dataset's structure, so the combination is what counts.
    data = combine if combine is not None else source
    sources = federation.get("SOURCES")
    if (
        data is not None
        and sources is not None
        and not named(
            component=get(
                category="data/sources" if combine is None else "data/combined",
                name=data,
            ),
            names=sources,
        )
    ):
        return f"strategy {strategy!r} supports sources {sources}, not {data!r}"
    if model is not None and initializer is not None:
        models = info(category="initializers", name=initializer).get("MODELS")
        if models is not None and model not in models:
            return f"initialization {initializer!r} is for {models}, not {model!r}"
    if client_model and strategy is not None and not federation.get("CLIENT_MODEL"):
        return (
            f"strategy {strategy!r} trains the shared model on "
            "every client; client_model needs a strategy that declares "
            "CLIENT_MODEL"
        )
    return None


def categories() -> tuple[str, ...]:
    """List leaf packages whose __init__ exposes a registry surface (`data/sources`).

    Parent surfaces such as `data` would repeat their children, so they are left out."""
    found = {
        path.parent.relative_to(PACKAGE_ROOT).as_posix()
        for path in PACKAGE_ROOT.rglob("__init__.py")
        if "surface(package=__name__)" in path.read_text(encoding="utf-8")
    }
    return tuple(
        sorted(
            category
            for category in found
            if not any(other.startswith(category + "/") for other in found)
        )
    )


def get(*, category: str, name: str) -> Any:
    """Import one selectable implementation by name."""
    # Components are duck-typed by category, so callers get Any, not type[object].
    if name in _REGISTERED.get(category, {}):
        return _REGISTERED[category][name]
    if name not in _components(category=category):
        raise _unknown(category=category, name=name)
    module_path = _components(category=category)[name][0]
    module: ModuleType = importlib.import_module(module_path)
    component = getattr(module, name)
    if not isinstance(component, type):
        raise TypeError(f"{module.__name__}.{name} is not a class")
    if module_path.startswith("kairots."):
        # Importing kairots.<category>.<Name> binds the submodule on the category
        # package; rebind the class so `from kairots.<category> import <Name>`
        # returns the class.
        category_package = importlib.import_module(
            "kairots." + category.replace("/", ".")
        )
        setattr(category_package, name, component)
    return component


def surface(*, package: str) -> tuple[Any, Any, Any, Any]:
    """Build a category package's lazy `get`, `names`, `__getattr__` and `__dir__`."""
    category = package.removeprefix("kairots.").replace(".", "/")

    def category_get(*, name: str) -> Any:
        return get(category=category, name=name)

    def category_names(*, task: str | None = None) -> tuple[str, ...]:
        return names(category=category, task=task)

    def module_getattr(name: str) -> Any:  # positional: PEP 562 hook.
        if name in category_names():
            return category_get(name=name)
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    def module_dir() -> list[str]:
        return sorted({"get", "names", *category_names()})

    return category_get, category_names, module_getattr, module_dir


def catalog(*, task: str | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    """Every category's selectable components and their declared constants."""
    return {
        category: {
            name: info(category=category, name=name)
            for name in names(category=category, task=task)
        }
        for category in categories()
    }
