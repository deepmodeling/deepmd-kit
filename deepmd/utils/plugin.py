# SPDX-License-Identifier: LGPL-3.0-or-later
"""Component registries and discovery of installed extensions."""
# copied from https://github.com/deepmodeling/dpdata/blob/a3e76d75de53f6076254de82d18605a010dc3b00/dpdata/plugin.py

import difflib
from abc import (
    ABCMeta,
)
from collections.abc import (
    Callable,
)
from functools import (
    cache,
)
from importlib import (
    metadata,
)
from typing import (
    Any,
    ClassVar,
)


@cache
def _component_loaders() -> dict[str, Callable[[], object]]:
    """Index installed components without importing their implementations."""
    return {
        entry.name: cache(entry.load)
        for entry in metadata.entry_points(group="deepmd.components")
    }


def load_components(data: dict[str, Any]) -> None:
    """Register the components selected by a training input before validation.

    Each entry point in the ``deepmd.components`` group uses the component's
    ``type`` as its name. Its module registers both the implementation and its
    argument schema on import. Shared components and nested models can refer
    to the same registration multiple times.
    """
    loaders = _component_loaders()
    if not loaders:
        return

    def visit(value: Any, field: str = "") -> None:
        if isinstance(value, list):
            for child in value:
                visit(child)
            return
        if not isinstance(value, dict):
            return
        # Task names can coincide with fields such as "info".
        if field in ("model_dict", "loss_dict"):
            for child in value.values():
                visit(child)
            return
        kind = value.get("type")
        if isinstance(kind, str) and kind in loaders:
            loaders[kind]()
        # Each task already contains its expanded shared references. Other
        # shared definitions and arbitrary metadata do not select components.
        for key, child in value.items():
            if key not in ("info", "shared_dict") and not str(key).startswith("_"):
                visit(child, key)

    visit(data)


class Plugin:
    """A class to register and restore plugins.

    Attributes
    ----------
    plugins : dict[str, object]
        plugins

    Examples
    --------
    >>> plugin = Plugin()
    >>> @plugin.register("xx")
        def xxx():
            pass
    >>> print(plugin.plugins["xx"])
    """

    def __init__(self) -> None:
        self.plugins = {}

    def __add__(self, other: "Plugin") -> "Plugin":
        self.plugins.update(other.plugins)
        return self

    def register(self, key: str) -> Callable[[object], object]:
        """Register a plugin.

        Parameters
        ----------
        key : str
            key of the plugin

        Returns
        -------
        Callable[[object], object]
            decorator
        """

        def decorator(object: object) -> object:
            self.plugins[key] = object
            return object

        return decorator

    def get_plugin(self, key: str) -> object:
        """Visit a plugin by key.

        Parameters
        ----------
        key : str
            key of the plugin

        Returns
        -------
        object
            the plugin
        """
        return self.plugins[key]


class VariantMeta:
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Remove `type` and keys that starts with underline."""
        obj = self.__new__(self, *args, **kwargs)
        kwargs.pop("type", None)
        to_pop = []
        for kk in kwargs:
            if kk[0] == "_":
                to_pop.append(kk)
        for kk in to_pop:
            kwargs.pop(kk, None)
        obj.__init__(*args, **kwargs)
        return obj


class VariantABCMeta(VariantMeta, ABCMeta):
    pass


class PluginVariant(metaclass=VariantABCMeta):
    """A class to remove `type` from input arguments."""

    pass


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
    for base in cls.__mro__:
        if method in vars(base):
            break
        for name in counterparts:
            if vars(base).get(name) not in (None, delegate, graph):
                raise TypeError(
                    f"Component {cls.__name__} overrides {name} "
                    f"without implementing {method}."
                )


def make_plugin_registry(name: str | None = None) -> type[object]:
    """Make a plugin registry.

    Parameters
    ----------
    name : Optional[str]
        the component name for error messages, e.g. descriptor or fitting.

    Examples
    --------
    >>> class BaseClass(make_plugin_registry()):
            pass
    """
    if name is None:
        name = "class"

    class PR:
        __plugins = Plugin()
        _validate_plugin: ClassVar[Callable[[Any], None] | None] = None

        @classmethod
        def register(cls, key: str) -> Callable[[object], object]:
            """Register a plugin after checking the registry's interface requirements.

            Parameters
            ----------
            key : str
                the key of a descriptor

            Returns
            -------
            callable[[object], object]
                the registered descriptor

            Examples
            --------
            >>> @BaseClass.register("some_class")
                class SomeClass(BaseClass):
                    pass
            """
            register = PR.__plugins.register(key)
            validate = cls._validate_plugin
            if validate is None:
                return register

            def checked(plugin: object) -> object:
                validate(plugin)
                return register(plugin)

            return checked

        @classmethod
        def find_class_by_type(cls, class_type: str | None) -> type[object] | None:
            """Resolve a built-in or installed component when available."""
            if class_type is None:
                return None
            plugins = cls.get_plugins()
            if class_type not in plugins:
                load = _component_loaders().get(class_type)
                if load is not None:
                    load()
            return plugins.get(class_type)

        @classmethod
        def get_class_by_type(cls, class_type: str) -> type[object]:
            """Get the class by the plugin type."""
            component = cls.find_class_by_type(class_type)
            if component is not None:
                return component
            matches = difflib.get_close_matches(class_type, cls.get_plugins())
            dym_message = f"Did you mean: {matches[0]}?" if matches else ""
            raise RuntimeError(f"Unknown {name} type: {class_type}. {dym_message}")

        @classmethod
        def get_plugins(cls) -> dict[str, type[object]]:
            """Get all the registered plugins."""
            return PR.__plugins.plugins

    return PR
