# SPDX-License-Identifier: LGPL-3.0-or-later
"""Look up model declarations by their position in a model definition."""

from collections.abc import (
    Callable,
)
from dataclasses import (
    dataclass,
    field,
)
from functools import (
    cache,
)
from importlib.metadata import (
    EntryPoint,
    entry_points,
)
from typing import (
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from dargs import (
        Argument,
    )

    from deepmd.components import (
        PluginRegistry,
    )
    from deepmd.config.arguments.plugin import (
        ArgsPlugin,
    )


@dataclass(frozen=True)
class Component:
    """Declare a component selectable in a model definition.

    Parameters
    ----------
    kind
        The category after ``deepmd.components.`` in the entry point group.
    name
        Canonical name stored in model definitions.
    constructor
        Component class. Each construction creates its own model state.
    fields
        Factory returning fresh public configuration fields.
    aliases
        Additional names pointing at the same declaration in package metadata.
    """

    kind: str
    name: str
    constructor: type
    fields: Callable[[], "Argument | list[Argument]"] = list
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.constructor, type) or not callable(self.fields):
            raise TypeError(f"Expected a class and a field factory for {self.name!r}.")
        if not isinstance(self.aliases, tuple) or not all(
            isinstance(tag, str) and tag for tag in self.names
        ):
            raise ValueError(
                "Component names must be nonempty strings with tuple aliases."
            )
        if len(self.names) != len(set(self.names)):
            raise ValueError(f"Duplicate {self.kind} name or alias in {self.names!r}.")

    @property
    def names(self) -> tuple[str, ...]:
        """Return the canonical name followed by its aliases."""
        return (self.name, *self.aliases)


@cache
def _builtins(kind: str) -> "ArgsPlugin | None":
    """Read the declarations of one category without constructing a model."""
    if kind == "descriptor":
        from deepmd.config.arguments.descriptor import descrpt_args_plugin as registry
    elif kind == "fitting":
        from deepmd.config.arguments.fitting import fitting_args_plugin as registry
    elif kind == "model":
        from deepmd.config.arguments.model import model_args_plugin as registry
    elif kind == "long_range":
        from deepmd.config.arguments.long_range import (
            long_range_args_plugin as registry,
        )
    elif kind == "interaction_kernel":
        from deepmd.config.arguments.long_range import (
            interaction_kernel_args_plugin as registry,
        )
    else:
        return None
    return registry


@cache
def class_registry(kind: str) -> type["PluginRegistry"]:
    """Import the implementation only when a caller needs a constructor."""
    if kind == "descriptor":
        from deepmd.dpmodel.descriptor import BaseDescriptor as base
    elif kind == "fitting":
        from deepmd.dpmodel.fitting import BaseFitting as base
    elif kind == "model":
        from deepmd.dpmodel.model import BaseModel as base
    elif kind == "long_range":
        from deepmd.dpmodel.long_range import BaseLongRange as base
    elif kind == "interaction_kernel":
        from deepmd.dpmodel.long_range import BaseInteractionKernel as base
    else:
        raise ValueError(f"Unknown model component category {kind!r}.")
    return base


@dataclass(frozen=True)
class _Provider:
    """Identify an installed declaration independently of its aliases.

    EntryPoint equality includes the name and omits the distribution.
    A provider instead owns one target in a distribution and category.
    """

    distribution: str
    target: str
    entry: EntryPoint = field(compare=False)


@cache
def _installed() -> dict[tuple[str, str], list[_Provider]]:
    """Index metadata once. Importing an entry point is a separate operation."""
    entries: dict[tuple[str, str], list[_Provider]] = {}
    prefix = "deepmd.components."
    for entry in entry_points():
        if not entry.group.startswith(prefix):
            continue
        kind = entry.group.removeprefix(prefix)
        provider = _Provider(entry.dist.name, entry.value, entry)
        entries.setdefault((kind, entry.name), []).append(provider)
    return entries


def _describe_provider(owner: type | Component | _Provider | None) -> str:
    if owner is None:
        return "missing"
    if isinstance(owner, Component):
        owner = owner.constructor
    if isinstance(owner, type):
        return f"deepmd-kit ({owner.__module__}:{owner.__qualname__})"
    return f"{owner.distribution} ({owner.target})"


def _owner(registry: "ArgsPlugin", name: str) -> Component | _Provider | None:
    """Require unique ownership before importing any matching package."""
    kind = registry.kind
    assert kind is not None
    declaration = registry.components.get(name)
    entries = _installed().get((kind, name))
    if not entries:
        return declaration
    # Compositions also select internal constructors that have no public
    # input fields. These names are reserved in the same category.
    builtin = declaration or class_registry(kind).get_plugins().get(name)
    if builtin is not None or len(entries) > 1:
        providers = sorted(map(_describe_provider, entries))
        if builtin is not None:
            providers.insert(0, _describe_provider(builtin))
        raise ValueError(
            f"Conflicting providers for deepmd.components.{kind} name {name!r}: "
            + ", ".join(providers)
        )
    return entries[0]


@cache
def _load(registry: "ArgsPlugin", provider: _Provider) -> Component:
    """Import a declaration once for all names of one installed provider."""
    entry = provider.entry
    try:
        declaration = entry.load()
    except (ImportError, AttributeError) as error:
        error.add_note(f"Loading {entry.group} from {_describe_provider(provider)}.")
        raise
    if not isinstance(declaration, Component) or declaration.kind != registry.kind:
        raise TypeError(
            f"{_describe_provider(provider)} must declare a Component in "
            f"{entry.group} for {entry.name!r}."
        )
    validate = class_registry(declaration.kind)._validate_plugin
    if validate is not None:
        validate(declaration.constructor)
    return declaration


@cache
def find(kind: str, name: str) -> Component | None:
    """Resolve an optional model component without extending private registries."""
    registry = _builtins(kind)
    if registry is None:
        return None
    owner = _owner(registry, name)
    if owner is None:
        return None
    if isinstance(owner, Component):
        declaration = owner
    else:
        declaration = _load(registry, owner)
        if name not in declaration.names:
            raise ValueError(
                f"{_describe_provider(owner)} does not declare {kind} name {name!r}. "
                f"Declared names: {declaration.names!r}."
            )
    # A lookup through an alias must also detect conflicts on the canonical
    # name and on every other spelling that can appear in an input.
    for tag in declaration.names:
        candidate = _owner(registry, tag)
        if candidate != owner:
            raise ValueError(
                f"Expected deepmd.components.{kind} name {tag!r} to point to "
                f"{_describe_provider(owner)}, got {_describe_provider(candidate)}."
            )
    return declaration


@cache
def installed_component(kind: str, name: str) -> Component | None:
    """Resolve installed names without loading built-in module implementations."""
    registry = _builtins(kind)
    if registry is None:
        return None
    if any((kind, tag) in _installed() for tag in registry.names(name)):
        return find(kind, name)
    return None


def lookup(kind: str, name: str) -> Component:
    """Resolve one model, descriptor, fitting, long-range term or kernel.

    Only installed entry points in the selected category may supply extensions.
    The name is never interpreted as a Python import path.
    """
    if _builtins(kind) is None:
        raise ValueError(f"Unknown model component category {kind!r}.")
    declaration = find(kind, name)
    if declaration is None:
        raise KeyError(
            f"Unknown {kind} {name!r}. Check the name or install the package "
            f"providing deepmd.components.{kind} entry {name!r}."
        )
    return declaration
