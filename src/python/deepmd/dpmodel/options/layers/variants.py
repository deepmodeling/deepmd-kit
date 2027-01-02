# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ordered argument factories for extensible input sections."""

from collections.abc import (
    Callable,
    Iterable,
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
    cache,
)
from typing import (
    Any,
)

from dargs import (
    Argument,
    Variant,
)

from deepmd.dpmodel.definition.names import (
    model_components,
)
from deepmd.dpmodel.definition.precision import (
    VALID_PRECISION,
)
from deepmd.dpmodel.definition.registry import (
    Component,
    class_registry,
    installed_component,
)
from deepmd.dpmodel.nn.layers.activation import (
    ACTIVATION_PARAMETERS,
    VALID_ACTIVATION,
)


def _choices(names: Iterable[str]) -> str:
    return ", ".join(f'"{name}"' for name in names) + "."


ACTIVATION_CHOICES = f"{_choices(VALID_ACTIVATION)} {ACTIVATION_PARAMETERS}"
PRECISION_CHOICES = _choices(sorted(VALID_PRECISION))

_Factory = Callable[[], Argument | list[Argument]]
_Registration = tuple[_Factory, tuple[str, ...], str]
_arguments: ContextVar[dict[tuple["ComponentFields", str], Argument] | None] = (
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


class ComponentFields:
    """Register factories returning a whole argument or its dictionary fields."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[str, _Registration] = {}
        self._names: dict[str, str] = {}

    def canonical_name(self, name: str) -> str | None:
        """Return the canonical spelling of a built-in choice."""
        return self._names.get(name)

    def names(self, name: str) -> tuple[str, ...]:
        """Return all spellings of a built-in choice, or the input name alone."""
        canonical = self.canonical_name(name)
        if canonical is None:
            return (name,)
        return (canonical, *self._entries[canonical][1])

    def component(self, name: str) -> Component | None:
        """Pair one public choice or alias with its built-in constructor."""
        canonical = self.canonical_name(name)
        return None if canonical is None else self._component(canonical)

    @cache
    def _component(self, name: str) -> Component | None:
        key = model_components({"type": name})[0] if self.kind == "model" else name
        constructor = class_registry(self.kind).registered_class(key)
        if constructor is None:
            return None
        factory, aliases, _ = self._entries[name]
        return Component(self.kind, name, constructor, factory, aliases)

    def __deepcopy__(self, memo: dict[int, Any]) -> "ComponentFields":
        """Keep nested schemas linked to the same installed components."""
        return self

    def register(
        self, name: str, alias: Sequence[str] | None = None, doc: str = ""
    ) -> Callable[[_Factory], _Factory]:
        """Register a factory with a canonical tag and optional aliases."""

        def register_arguments(factory: _Factory) -> _Factory:
            aliases = tuple(alias or ())
            names = (name, *aliases)
            if len(set(names)) != len(names) or self._names.keys() & set(names):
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
        if (self, name) not in arguments:
            arguments[self, name] = _argument(name, *self._entries[name])
        # A nested factory may customize documentation or mutable defaults
        # before its sibling is built. Only the cache owns the template.
        return _copy_argument(arguments[self, name])

    @argument_scope()
    def choices(self, allowed: Callable[[str], bool] | None = None) -> list[Argument]:
        """Evaluate selected factories in registration order."""
        return [
            self.get_argument(name)
            for name in self._entries
            if allowed is None or allowed(name)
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
        registry: ComponentFields,
        *,
        default_tag: str = "",
        doc: str = "",
        allowed: Callable[[str], bool] | None = None,
    ) -> None:
        self._kind = registry.kind
        self._allowed = allowed
        super().__init__(
            "type",
            registry.choices(allowed),
            optional=bool(default_tag),
            default_tag=default_tag,
            doc=doc,
        )

    def get_choice(self, argdict: dict, path: list[str] | None = None) -> Argument:
        """Resolve the selected declaration before dargs traverses its fields."""
        tag = argdict.get(self.flag_name, self.default_tag)
        if isinstance(tag, str) and tag:
            component = installed_component(self._kind, tag)
            if (
                component is not None
                and component.name not in self.choice_dict
                and (self._allowed is None or self._allowed(component.name))
            ):
                self.extend_choices(
                    [_argument(component.name, component.fields, component.aliases)]
                )
            if tag in self.choice_alias:
                argdict[self.flag_name] = self.choice_alias[tag]
        return super().get_choice(argdict, path)
