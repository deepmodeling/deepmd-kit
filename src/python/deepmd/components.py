# SPDX-License-Identifier: LGPL-3.0-or-later
"""Component registries and discovery of installed extensions."""
# copied from https://github.com/deepmodeling/dpdata/blob/a3e76d75de53f6076254de82d18605a010dc3b00/dpdata/plugin.py

import difflib
from abc import (
    ABCMeta,
)
from collections.abc import (
    Callable,
    Mapping,
)
from functools import (
    cache,
)
from importlib import (
    metadata,
)
from types import (
    MappingProxyType,
)
from typing import (
    Any,
    ClassVar,
)

# The model type and its descriptor use the same DPA4 family names.
DESCRIPTOR_TYPE_ALIASES = {
    "se_e2_a": ("se_a",),
    "dpa4c": ("DPA4C",),
    "dpa4": ("DPA4", "SeZM", "sezm"),
    "se_e3": ("se_at", "se_a_3be", "se_t"),
    "se_e2_r": ("se_r",),
    "se_atten": ("dpa1",),
}
FITTING_TYPE_ALIASES = {"dpa4_ener": ("sezm_ener",)}
DPA4_TYPES = ("dpa4", *DESCRIPTOR_TYPE_ALIASES["dpa4"])
DPA4_DESCRIPTOR_TYPES = (*DPA4_TYPES, "dpa4c", *DESCRIPTOR_TYPE_ALIASES["dpa4c"])
DPA4_ENERGY_FITTINGS = ("dpa4_ener", *FITTING_TYPE_ALIASES["dpa4_ener"])


def canonical_descriptor_type(tag: str) -> str:
    """Resolve built-in descriptor aliases and preserve other registered names."""
    for name, aliases in DESCRIPTOR_TYPE_ALIASES.items():
        if tag in aliases:
            return name
    return tag


def model_components(data: dict) -> tuple[str, dict | None]:
    """Resolve the model family and descriptor for construction and selection."""
    kind = data.get("type", "standard")
    if kind in DPA4_TYPES:
        return "standard", {"type": "dpa4", **data.get("descriptor", {})}
    return kind, data.get("descriptor")


def check_version_compatibility(
    current_version: int,
    maximum_supported_version: int,
    minimal_supported_version: int = 1,
) -> None:
    """Reject component records outside the reader's inclusive version range."""
    if not minimal_supported_version <= current_version <= maximum_supported_version:
        raise ValueError(
            f"Current version {current_version} is not compatible with supported versions "
            f"[{minimal_supported_version}, {maximum_supported_version}]."
        )


def j_get_type(data: dict[str, Any], class_name: str) -> str:
    """Read the component tag required for registry selection."""
    if "type" not in data:
        raise KeyError(f"Missing required field 'type' in {class_name}.")
    return data["type"]


@cache
def _component_loaders() -> dict[str, list[Callable[[], object]]]:
    """Index installed components without importing their implementations."""
    loaders = {}
    for entry in metadata.entry_points(group="deepmd.components"):
        loaders.setdefault(entry.name, []).append(cache(entry.load))
    return loaders


def load_component(name: str) -> bool:
    """Import the entry point selected by a component name, if installed."""
    loaders = _component_loaders().get(name)
    if loaders is None:
        return False
    if len(loaders) > 1:
        raise RuntimeError(
            f"Multiple entry points provide deepmd.components name {name!r}. "
            "Install only one provider for this component."
        )
    loaders[0]()
    return True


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


class PluginRegistry:
    """Resolve component names within a family of implementations.

    A base class declares a family with ``registry="descriptor"``. A runtime
    class can use ``registry=BaseDescriptor`` to implement that family's
    definitions. Each entry in ``_implementations`` binds a definition to
    one runtime class for all its names. Extensions can also register
    directly on a runtime without changing the portable definitions.
    """

    _aliases: ClassVar[dict[str, tuple[str, ...]]] = {}
    _definitions: ClassVar[type["PluginRegistry"] | None] = None
    _implementations: ClassVar[dict[type, type]]
    _plugins: ClassVar[dict[str, type]]
    _registry_name: ClassVar[str]
    _registry_owner: ClassVar[type["PluginRegistry"]]
    _validate_plugin: ClassVar[Callable[[type], None] | None] = None

    def __init_subclass__(
        cls, *, registry: str | type["PluginRegistry"] | None = None, **kwargs: Any
    ) -> None:
        super().__init_subclass__(**kwargs)
        if registry is None:
            return
        cls._registry_owner = cls
        cls._plugins = {}
        cls._implementations = {}
        if isinstance(registry, str):
            cls._registry_name = registry
            cls._definitions = None
        else:
            cls._registry_name = registry._registry_name
            cls._definitions = registry

    @classmethod
    def register(cls, key: str) -> Callable[[type], type]:
        """Register a component and its configured aliases after checking its interface."""

        def register_component(component: type) -> type:
            if cls._validate_plugin is not None:
                cls._validate_plugin(component)
            names = (key, *cls._aliases.get(key, ()))
            for name in names:
                owner = cls._lookup(name)
                if owner is not None and owner is not component:
                    raise ValueError(
                        f"Cannot register {component} for {cls._registry_name} "
                        f"type {name!r}, already registered to {owner}."
                    )
            cls._plugins.update(dict.fromkeys(names, component))
            return component

        return register_component

    @classmethod
    def get_plugins(cls) -> Mapping[str, type]:
        """Return a read-only snapshot of available implementations.

        Use ``register`` to validate a component and install its aliases.
        """
        if cls._definitions is None:
            return MappingProxyType(cls._plugins.copy())
        plugins = {
            key: component
            for key, definition in cls._definitions.get_plugins().items()
            if (component := cls._implementations.get(definition)) is not None
        }
        plugins.update(cls._plugins)
        return MappingProxyType(plugins)

    @classmethod
    def _lookup(cls, key: str) -> type | None:
        """Prefer a registered extension, then bind the requested definition."""
        if cls._definitions is None or key in cls._plugins:
            return cls._plugins.get(key)
        definition = cls._definitions._plugins.get(key)
        return cls._implementations.get(definition) if definition is not None else None

    @classmethod
    def find_class_by_type(cls, class_type: str | None) -> type | None:
        """Resolve a built-in or installed component when available."""
        if class_type is None:
            return None
        component = cls._lookup(class_type)
        if component is None and load_component(class_type):
            return cls._lookup(class_type)
        return component

    @classmethod
    def get_class_by_type(cls, class_type: str) -> type:
        """Select the component by name, suggesting close matches on failure."""
        component = cls.find_class_by_type(class_type)
        if component is not None:
            return component
        matches = difflib.get_close_matches(class_type, cls.get_plugins())
        suggestion = f" Did you mean: {matches[0]}?" if matches else ""
        raise RuntimeError(
            f"Unknown {cls._registry_name} type: {class_type}.{suggestion}"
        )
