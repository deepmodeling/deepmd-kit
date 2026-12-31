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
from typing import (
    Any,
)

from dargs import (
    Argument,
    Variant,
)

from deepmd.components import (
    load_component,
)

_Factory = Callable[[], Argument | list[Argument]]
_Registration = tuple[_Factory, tuple[str, ...], str]
_arguments: ContextVar[dict[tuple["ArgsPlugin", str], Argument] | None] = ContextVar(
    "arguments", default=None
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
        self._entries: dict[str, _Registration] = {}
        self._names: dict[str, str] = {}

    def __deepcopy__(self, memo: dict[int, Any]) -> "ArgsPlugin":
        """Keep nested schemas linked to the same installed components."""
        return self

    def register(
        self, name: str, alias: Sequence[str] | None = None, doc: str = ""
    ) -> Callable[[_Factory], _Factory]:
        """Register a factory with a canonical tag and optional aliases."""

        def register_arguments(factory: _Factory) -> _Factory:
            aliases = tuple(alias or ())
            names = (name, *aliases)
            if len(set(names)) != len(names) or any(
                tag in self._names for tag in names
            ):
                raise ValueError(f"Duplicate argument name or alias in {names!r}.")
            self._names.update(dict.fromkeys(names, name))
            self._entries[name] = factory, aliases, doc
            return factory

        return register_arguments

    @argument_scope()
    def get_argument(self, name: str) -> Argument:
        """Get one registered argument by its canonical tag."""
        arguments = _arguments.get()
        assert arguments is not None
        if (self, name) in arguments:
            # dargs inserts mutable defaults by reference. A nested model
            # must own its defaults and any changes to its documentation.
            return deepcopy(arguments[self, name])
        if name not in self._entries:
            raise KeyError(f"Unknown argument plugin: {name}")
        factory, alias, doc = self._entries[name]
        result = factory()
        if isinstance(result, list):
            for index, field in enumerate(result):
                if not isinstance(field, Argument):
                    raise TypeError(
                        f"Argument factory {name!r} must return Arguments, "
                        f"got {type(field).__name__} at index {index}."
                    )
            result = Argument(name, dict, sub_fields=result, alias=alias, doc=doc)
        elif not isinstance(result, Argument):
            raise TypeError(
                f"Argument factory {name!r} must return an Argument or a list "
                f"of Arguments, got {type(result).__name__}."
            )
        elif result.name != name:
            raise ValueError(f"Factory {name!r} returned argument {result.name!r}.")
        else:
            result.alias = tuple(dict.fromkeys((*alias, *result.alias)))
            result.doc = doc or result.doc
        arguments[self, name] = result
        return result

    @argument_scope()
    def get_all_argument(
        self, allowed: Callable[[str], bool] | None = None
    ) -> list[Argument]:
        """Evaluate selected factories in registration order."""
        return [
            self.get_argument(name)
            for name in self._entries
            if allowed is None or allowed(name)
        ]


class ComponentVariant(Variant):
    """Discover installed components only at a schema-defined type selection.

    Free-form mappings may also contain a ``type`` field. Only a dargs variant
    selects an implementation. A known choice or alias takes precedence over
    an installed entry point with the same name.
    """

    def __init__(
        self,
        *registries: ArgsPlugin,
        default_tag: str = "",
        doc: str = "",
        allowed: Callable[[str], bool] | None = None,
    ) -> None:
        self._registries = registries
        self._allowed = allowed
        choices = [
            choice
            for registry in registries
            for choice in registry.get_all_argument(allowed)
        ]
        super().__init__(
            "type",
            choices,
            optional=bool(default_tag),
            default_tag=default_tag,
            doc=doc,
        )

    def get_choice(self, argdict: dict, path: list[str] | None = None) -> Argument:
        """Load the selected extension before dargs traverses its fields."""
        tag = argdict.get(self.flag_name)
        if (
            isinstance(tag, str)
            and tag not in self.choice_dict
            and tag not in self.choice_alias
        ):
            if not any(tag in registry._names for registry in self._registries):
                load_component(tag)
            for registry in self._registries:
                name = registry._names.get(tag)
                if name is not None and (self._allowed is None or self._allowed(name)):
                    self.add_choice(registry.get_argument(name))
                    # dargs converts known aliases before requesting the choice.
                    argdict[self.flag_name] = name
                    break
        return super().get_choice(argdict, path)
