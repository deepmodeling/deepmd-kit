# SPDX-License-Identifier: LGPL-3.0-or-later
"""Look up model declarations by their position in a model definition."""

import difflib
from abc import (
    ABCMeta,
)
from collections.abc import (
    Callable,
    Mapping,
)
from dataclasses import (
    dataclass,
    field,
)
from functools import (
    cache,
)
from importlib import (
    import_module,
)
from importlib.metadata import (
    EntryPoint,
    entry_points,
)
from types import (
    MappingProxyType,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Self,
)

from deepmd.dpmodel.definition.names import (
    j_get_type,
)

if TYPE_CHECKING:
    from dargs import (
        Argument,
    )

    from deepmd.dpmodel.nn.experts.routing import (
        ExpertScenario,
    )
    from deepmd.dpmodel.options.layers.variants import (
        ComponentFields,
    )


# copied from https://github.com/deepmodeling/dpdata/blob/a3e76d75de53f6076254de82d18605a010dc3b00/dpdata/plugin.py
class VariantMeta(ABCMeta):
    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        """Select a concrete component before removing configuration metadata."""
        obj = cls.__new__(cls, *args, **kwargs)
        fields = {
            key: value
            for key, value in kwargs.items()
            if key != "type" and not key.startswith("_")
        }
        obj.__init__(*args, **fields)
        return obj


class PluginVariant(metaclass=VariantMeta):
    """Accept a component type and annotated fields as construction inputs."""


def check_graph_implementation(
    cls: type,
    method: str,
    counterparts: tuple[str, ...],
    *,
    delegate: Callable | None = None,
) -> None:
    """Reject plugins whose graph implementation bypasses an override.

    A subclass can inherit the graph equations and the matching public
    methods together. A replacement equation must also supply a graph
    implementation at least as close in the method resolution order.
    A runtime may delegate its public entry points directly to the graph.
    """
    graph = getattr(cls, method, None)
    if not callable(graph) or getattr(graph, "__isabstractmethod__", False):
        raise TypeError(f"Component {cls.__name__} must implement {method}.")
    # Only the first definition in the MRO can override a given entry point.
    # A delegate can shadow a framework stub farther down the hierarchy.
    for name in counterparts:
        for base in cls.__mro__:
            if method in vars(base):
                break
            if name not in vars(base):
                continue
            if vars(base)[name] not in (delegate, graph):
                raise TypeError(
                    f"Component {cls.__name__} overrides {name} "
                    f"without implementing {method}."
                )
            break


# Only these modules can provide built-in equations. Importing a module
# registers its concrete classes, including when it is imported directly.
_BUILTIN_MODULES = {
    "descriptor": {
        "se_atten": "descriptor.dpa1.descriptor",
        "se_atten_v2": "descriptor.dpa1.descriptor",
        "dpa2": "descriptor.dpa2.descriptor",
        "dpa3": "descriptor.dpa3.descriptor",
        "dpa4": "descriptor.dpa4.network.descriptor",
        "dpa4c": "descriptor.dpa4c.network.descriptor",
        "hybrid": "descriptor.representation.hybrid",
        "se_e2_a": "descriptor.se.se_a",
        "se_e2_r": "descriptor.se.se_r",
        "se_e3": "descriptor.se.se_t",
        "se_e3_tebd": "descriptor.se.se_t_tebd",
        "unimol": "descriptor.unimol.descriptor",
    },
    "fitting": {
        "density": "fitting.heads.density",
        "dipole": "fitting.heads.dipole",
        "dos": "fitting.heads.dos",
        "dpa4_ener": "fitting.heads.dpa4_energy",
        "ener": "fitting.heads.energy",
        "polar": "fitting.heads.polarizability",
        "population": "fitting.heads.population",
        "property": "fitting.heads.property",
        "unimol_pretrain": "fitting.heads.unimol_pretrain",
        "invar": "fitting.projection.invariant",
    },
}

# Subclasses may override the equations while retaining the same parameters.
BUILTIN_DESCRIPTORS: set[type] = set()
BUILTIN_FITTINGS: set[type] = set()


class PluginRegistry:
    """Resolve names and aliases for a single family of model components.

    Each base declares its input category with, for example,
    ``registry="descriptor"``. Installed components supply the same class to
    the schema, construction and deserialization paths.
    """

    _aliases: ClassVar[dict[str, tuple[str, ...]]] = {}
    # A family defined in one module can declare all names on its classes.
    _builtin_module: ClassVar[str | None] = None
    _builtin_modules: ClassVar[dict[str, str]]
    _plugins: ClassVar[dict[str, type]]
    _registry_name: ClassVar[str]
    _registry_owner: ClassVar[type["PluginRegistry"]]
    _validate_plugin: ClassVar[Callable[[type], None] | None] = None

    def __init_subclass__(cls, *, registry: str | None = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if registry is None:
            return
        cls._registry_owner = cls
        cls._plugins = {}
        cls._registry_name = registry
        cls._builtin_modules = {
            tag: f"deepmd.dpmodel.{module}"
            for key, module in _BUILTIN_MODULES.get(registry, {}).items()
            for tag in (key, *cls._aliases.get(key, ()))
        }

    @classmethod
    def registered_class(cls, name: str) -> type | None:
        """Resolve a local constructor without consulting installed entry points."""
        if name not in cls._plugins:
            module = cls._builtin_modules.get(name, cls._builtin_module)
            if module is not None:
                import_module(module)
        return cls._plugins.get(name)

    @classmethod
    def register(cls, key: str) -> Callable[[type], type]:
        """Register a component and its configured aliases after checking its interface."""

        def register_component(component: type) -> type:
            if component.__module__ != cls._builtin_module:
                cls.registered_class(key)
            return cls._register(key, component)

        return register_component

    @classmethod
    def _register(cls, key: str, component: type) -> type:
        if cls._validate_plugin is not None:
            cls._validate_plugin(component)
        names = (key, *cls._aliases.get(key, ()))
        for name in names:
            owner = cls._plugins.get(name)
            if owner is not None and owner is not component:
                raise ValueError(
                    f"Cannot register {component} for {cls._registry_name} "
                    f"type {name!r}, already registered to {owner}."
                )
        cls._plugins.update(dict.fromkeys(names, component))
        return component

    @classmethod
    def get_plugins(cls) -> Mapping[str, type]:
        """Return a read-only snapshot of available implementations.

        Use ``register`` to validate a component and install its aliases.
        """
        if cls._builtin_module is not None:
            import_module(cls._builtin_module)
        for name in cls._builtin_modules:
            cls.registered_class(name)
        return MappingProxyType(cls._plugins.copy())

    @classmethod
    def find_class_by_type(cls, class_type: str | None) -> type | None:
        """Resolve a built-in or installed component when available."""
        if class_type is None:
            return None
        declaration = installed_component(cls._registry_name, class_type)
        if declaration is None:
            return cls.registered_class(class_type)
        return declaration.constructor

    @classmethod
    def get_class_by_type(cls, class_type: str) -> type:
        """Select the component by name, suggesting close matches on failure."""
        component = cls.find_class_by_type(class_type)
        if component is not None:
            return component
        names = cls._builtin_modules.keys() | cls._plugins.keys()
        matches = difflib.get_close_matches(class_type, names)
        suggestion = f" Did you mean: {matches[0]}?" if matches else ""
        raise RuntimeError(
            f"Unknown {cls._registry_name} type: {class_type}.{suggestion}"
        )


class AtomicComponent(PluginVariant, PluginRegistry):
    """A descriptor or fitting network with optional task and element weights.

    A named component uses the same constructor for fresh parameters
    and for restoring its recorded state.
    """

    # Level zero binds the complete component. Partial sharing requires
    # a component-specific binding in the trainable implementation.
    shared_levels: ClassVar[tuple[int, ...]] = (0,)

    @classmethod
    def _register_builtin(cls, key: str) -> Callable[[type], type]:
        """Record the original implementation independently of plugin registration."""

        def register(component: type) -> type:
            if component.__module__ != cls._builtin_modules[key]:
                raise ValueError(f"Expected {key!r} in {cls._builtin_modules[key]}.")
            cls._register(key, component)
            classes = (
                BUILTIN_DESCRIPTORS
                if cls._registry_name == "descriptor"
                else BUILTIN_FITTINGS
            )
            classes.add(component)
            return component

        return register

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        if cls is cls._registry_owner:
            cls = cls.get_class_by_type(j_get_type(kwargs, cls._registry_name))
        return object.__new__(cls)

    @classmethod
    def deserialize(cls, data: dict) -> Self:
        """Read the component type from a portable record."""
        if cls is cls._registry_owner:
            return cls.get_class_by_type(data["type"]).deserialize(data)
        raise NotImplementedError(f"Not implemented in class {cls.__name__}")

    def has_experts(self) -> bool:
        """Whether the forward accepts expert conditions for task-dependent weights."""
        return False

    def has_expert_router(self) -> bool:
        """Whether a learned router combines experts for each condition."""
        return False

    def router_reads_state(self) -> bool:
        """Whether routing depends on the electronic state of the frame."""
        return False

    def slot_elements(self) -> list[str] | None:
        """Return elements in slot order, or None without element increments."""
        return None

    def merge_experts(self, scenario: "ExpertScenario") -> Self:
        """Fold task and expert increments into the weights for one scenario.

        A component without experts already uses the same weights for every
        scenario. Components with experts may retain the selected elements'
        increments after folding the router.
        """
        return self

    def expert_options(self) -> dict[str, Any]:
        """Return the expert configuration of the current weights."""
        return {}

    def branch_local_parameters(self) -> list[Any]:
        """Return the parameters each task retains when sharing this component."""
        return []

    def element_banks(self) -> tuple[list[Any], list[int]]:
        """Return element-specific weights and the slot of every atom type.

        Slot zero has no row. A positive slot z selects row z - 1, so only
        rows corresponding to elements in the batch need gradient reduction.
        """
        return [], []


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
def _builtins(kind: str) -> "ComponentFields | None":
    """Read the declarations of one category without constructing a model."""
    if kind == "descriptor":
        from deepmd.dpmodel.options.descriptor.choices import (
            descriptor_fields as registry,
        )
    elif kind == "fitting":
        from deepmd.dpmodel.options.model.fitting import fitting_fields as registry
    elif kind == "model":
        from deepmd.dpmodel.options.model.composition import model_fields as registry
    elif kind == "long_range":
        from deepmd.dpmodel.options.model.long_range import (
            long_range_fields as registry,
        )
    elif kind == "interaction_kernel":
        from deepmd.dpmodel.options.model.long_range import kernel_fields as registry
    else:
        return None
    return registry


@cache
def class_registry(kind: str) -> type["PluginRegistry"]:
    """Import the implementation only when a caller needs a constructor."""
    if kind == "descriptor":
        from deepmd.dpmodel.descriptor.representation.backbone import (
            BaseDescriptor as base,
        )
    elif kind == "fitting":
        from deepmd.dpmodel.fitting.projection.readout import BaseFitting as base
    elif kind == "model":
        from deepmd.dpmodel.composition.evaluation.model import BaseModel as base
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


def _owner(registry: "ComponentFields", name: str) -> Component | _Provider | None:
    """Require unique ownership before importing any matching package."""
    kind = registry.kind
    declaration = registry.component(name)
    entries = _installed().get((kind, name))
    if not entries:
        return declaration
    # Compositions also select internal constructors that have no public
    # input fields. These names are reserved in the same category.
    builtin = declaration or class_registry(kind).registered_class(name)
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
def _load(registry: "ComponentFields", provider: _Provider) -> Component:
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
