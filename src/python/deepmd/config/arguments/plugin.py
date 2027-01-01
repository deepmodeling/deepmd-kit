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
    copy,
    deepcopy,
)
from functools import (
    cached_property,
)
from typing import (
    Any,
)

from dargs import (
    Argument,
    Variant,
)

from deepmd.components import (
    PluginRegistry,
    model_components,
)
from deepmd.dpmodel.registry import (
    Component,
    find,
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


def _copy_argument(template: Argument) -> Argument:
    """Copy schema containers and defaults, retaining immutable type information.

    Parent factories repeatedly embed full descriptor and fitting schemas.
    Copy only the mutable parts of dargs nodes and respect custom copy
    behavior for extensions with additional state.
    """
    if type(template) is not Argument:
        return deepcopy(template)
    result = copy(template)
    result.default = deepcopy(template.default)
    result.alias = copy(template.alias)
    result.sub_fields = {
        key: _copy_argument(value) for key, value in template.sub_fields.items()
    }
    result.sub_variants = {}
    for key, variant in template.sub_variants.items():
        if type(variant) not in (Variant, ComponentVariant):
            result.sub_variants[key] = deepcopy(variant)
            continue
        cloned = copy(variant)
        cloned.choice_alias = variant.choice_alias.copy()
        cloned.choice_dict = {
            tag: _copy_argument(choice) for tag, choice in variant.choice_dict.items()
        }
        result.sub_variants[key] = cloned
    return result


class ArgsPlugin:
    """Register factories returning a whole argument or its dictionary fields."""

    def __init__(self, base: type[PluginRegistry] | None = None) -> None:
        self.kind = base._registry_name if base is not None else None
        self.constructors = base.get_plugins() if base is not None else {}
        self.validate = base._validate_plugin if base is not None else None
        self._entries: dict[str, _Registration] = {}
        self._names: set[str] = set()

    @cached_property
    def components(self) -> dict[str, Component]:
        """Pair public options with the corresponding built-in model classes."""
        assert self.kind is not None
        declarations = {}
        for name, (factory, aliases, _) in self._entries.items():
            key = model_components({"type": name})[0] if self.kind == "model" else name
            if key in self.constructors:
                component = Component(
                    self.kind, name, self.constructors[key], factory, aliases
                )
                declarations.update(dict.fromkeys(component.names, component))
        return declarations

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
            if len(set(names)) != len(names) or self._names.intersection(names):
                raise ValueError(f"Duplicate argument name or alias in {names!r}.")
            self._names.update(names)
            self._entries[name] = factory, aliases, doc
            return factory

        return register_arguments

    @argument_scope()
    def get_argument(self, name: str) -> Argument:
        """Get one registered argument by its canonical tag."""
        arguments = _arguments.get()
        assert arguments is not None
        if (self, name) not in arguments:
            arguments[self, name] = _argument(name, *self._entries[name])
        # A nested factory may customize documentation or mutable defaults
        # before its sibling is built. Only the cache owns the template.
        return _copy_argument(arguments[self, name])

    @argument_scope()
    def get_all_argument(
        self, allowed: Callable[[Component], bool] | None = None
    ) -> list[Argument]:
        """Evaluate selected factories in registration order."""
        return [
            self.get_argument(name)
            for name in self._entries
            if allowed is None or allowed(self.components[name])
        ]


def _argument(
    name: str, factory: _Factory, aliases: tuple[str, ...], doc: str = ""
) -> Argument:
    """Build a fresh schema using only the names declared by the provider."""
    result = factory()
    if isinstance(result, list):
        for index, field in enumerate(result):
            if not isinstance(field, Argument):
                raise TypeError(
                    f"Argument factory {name!r} must return Arguments, "
                    f"got {type(field).__name__} at index {index}."
                )
        return Argument(name, dict, sub_fields=result, alias=aliases, doc=doc)
    if not isinstance(result, Argument):
        raise TypeError(
            f"Argument factory {name!r} must return an Argument or a list "
            f"of Arguments, got {type(result).__name__}."
        )
    if result.name != name or set(result.alias).difference(aliases):
        raise ValueError(
            f"Expected argument {name!r} with aliases {aliases!r}, "
            f"got {result.name!r} with aliases {result.alias!r}."
        )
    result.alias = aliases
    result.doc = doc or result.doc
    return result


class ComponentVariant(Variant):
    """Select extensions only at model component positions in the input."""

    def __init__(
        self,
        registry: ArgsPlugin,
        *,
        default_tag: str = "",
        doc: str = "",
        allowed: Callable[[Component], bool] | None = None,
    ) -> None:
        self._kind = registry.kind
        self._allowed = allowed
        super().__init__(
            "type",
            registry.get_all_argument(allowed),
            optional=bool(default_tag),
            default_tag=default_tag,
            doc=doc,
        )

    def get_choice(self, argdict: dict, path: list[str] | None = None) -> Argument:
        """Resolve the selected declaration before dargs traverses its fields."""
        tag = argdict.get(self.flag_name, self.default_tag)
        if self._kind is not None and isinstance(tag, str) and tag:
            component = find(self._kind, tag)
            if (
                component is not None
                and component.name not in self.choice_dict
                and (self._allowed is None or self._allowed(component))
            ):
                self.extend_choices(
                    [_argument(component.name, component.fields, component.aliases)]
                )
            if tag in self.choice_alias:
                argdict[self.flag_name] = self.choice_alias[tag]
        return super().get_choice(argdict, path)
