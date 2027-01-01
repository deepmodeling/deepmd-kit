# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ordered argument factories for extensible input sections."""

from collections.abc import (
    Callable,
    Iterator,
    Sequence,
)
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from copy import (
    deepcopy,
)

from dargs import (
    Argument,
)

from deepmd.utils.plugin import (
    Plugin,
)

_Factory = Callable[[], Argument | list[Argument]]
_Registration = tuple[str, tuple[str, ...] | None, str]
_arguments: ContextVar[dict[tuple["ArgsPlugin", _Registration], Argument] | None] = (
    ContextVar("arguments", default=None)
)


@contextmanager
def argument_scope() -> Iterator[None]:
    """Evaluate each registration once while building a nested input schema.

    Model compositions and hybrid descriptors recursively visit the same
    registries. A scope is local to one build, so independent callers see
    current plugins and never share mutable arguments.
    """
    if _arguments.get() is not None:
        yield
        return
    token = _arguments.set({})
    try:
        yield
    finally:
        _arguments.reset(token)


class ArgsPlugin:
    """Register factories returning a whole argument or its dictionary fields."""

    def __init__(self) -> None:
        self.__plugin = Plugin()

    def register(
        self, name: str, alias: Sequence[str] | None = None, doc: str = ""
    ) -> Callable[[_Factory], _Factory]:
        """Register a factory with a canonical tag and optional aliases."""
        aliases = None if alias is None else tuple(alias)
        return self.__plugin.register((name, aliases, doc))

    def _argument(self, key: _Registration, factory: _Factory) -> Argument:
        arguments = _arguments.get()
        assert arguments is not None
        if (self, key) in arguments:
            # dargs inserts mutable defaults by reference. A nested model
            # must own its defaults and any changes to its documentation.
            return deepcopy(arguments[self, key])
        result = factory()
        if isinstance(result, list):
            name, alias, doc = key
            result = Argument(name, dict, sub_fields=result, alias=alias, doc=doc)
        elif not isinstance(result, Argument):
            raise ValueError(f"Invalid return type {type(result)}")
        arguments[self, key] = result
        return result

    @argument_scope()
    def get_all_argument(self, exclude_hybrid: bool = False) -> list[Argument]:
        """Return variants in registration order, excluding nested hybrids."""
        return [
            self._argument(key, factory)
            for key, factory in self.__plugin.plugins.items()
            if not (exclude_hybrid and key[0] == "hybrid")
        ]

    @argument_scope()
    def get_argument(self, name: str) -> Argument:
        """Get one registered argument by its canonical tag."""
        for key, factory in self.__plugin.plugins.items():
            if key[0] == name:
                return self._argument(key, factory)
        raise KeyError(f"Unknown argument plugin: {name}")
