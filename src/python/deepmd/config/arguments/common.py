# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training fields derived from component parameters and input syntax."""

from collections.abc import (
    Callable,
    Iterable,
)
from copy import (
    deepcopy,
)
from dataclasses import (
    MISSING,
    fields,
    is_dataclass,
)
from inspect import (
    Parameter,
    signature,
)
from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.dpmodel.nn.network import (
    ACTIVATION_PARAMETERS,
    VALID_ACTIVATION,
)
from deepmd.dpmodel.precision import (
    VALID_PRECISION,
)


def _choices(names: Iterable[str]) -> str:
    return ", ".join(f'"{name}"' for name in names) + "."


ACTIVATION_CHOICES = f"{_choices(VALID_ACTIVATION)} {ACTIVATION_PARAMETERS}"
PRECISION_CHOICES = _choices(sorted(VALID_PRECISION))


def valid_pairs(pairs: list[list[int]]) -> bool:
    """Require the two type indices of each excluded pair."""
    return all(len(pair) == 2 and all(type(i) is int for i in pair) for pair in pairs)


def component_field(component: type) -> Callable[..., Argument]:
    """Bind training fields to the defaults of a reference component.

    Only explicitly listed parameters are public. Input-specific defaults,
    required values and derived options are declared directly with Argument.
    """
    parameters = signature(component.__init__).parameters
    factories = {
        item.name: item.default_factory
        for item in (fields(component) if is_dataclass(component) else ())
        if item.default_factory is not MISSING
    }

    def field(name: str, dtype: type | list[Any], **options: Any) -> Argument:
        if name in factories:
            return Argument(
                name, dtype, optional=True, default=factories[name](), **options
            )
        default = parameters[name].default
        if default is Parameter.empty:
            raise ValueError(f"{component.__name__}.{name} has no default")
        # dargs inserts mutable defaults into normalized inputs by reference.
        return Argument(
            name, dtype, optional=True, default=deepcopy(default), **options
        )

    return field
