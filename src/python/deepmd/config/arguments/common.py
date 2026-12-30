# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training fields derived from component parameters and input syntax."""

from collections.abc import (
    Callable,
    Iterable,
)
from copy import (
    deepcopy,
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

from deepmd.dpmodel.precision import (
    VALID_PRECISION,
)

VALID_ACTIVATION = (
    "gelu",
    "gelu_erf",
    "gelu_tf",
    "linear",
    "none",
    "relu",
    "relu6",
    "sigmoid",
    "silu",
    "silut",
    "softplus",
    "tanh",
)


def _choices(names: Iterable[str]) -> str:
    return ", ".join(f'"{name}"' for name in names) + "."


ACTIVATION_CHOICES = _choices(VALID_ACTIVATION)
PRECISION_CHOICES = _choices(sorted(VALID_PRECISION))


def component_field(component: type) -> Callable[..., Argument]:
    """Bind training fields to the defaults of a reference component.

    Only explicitly listed parameters are public. Input-specific defaults,
    required values and derived options are declared directly with Argument.
    """
    parameters = signature(component.__init__).parameters

    def field(name: str, dtype: type | list[Any], **options: Any) -> Argument:
        default = parameters[name].default
        if default is Parameter.empty:
            raise ValueError(f"{component.__name__}.{name} has no default")
        # dargs inserts mutable defaults into normalized inputs by reference.
        return Argument(
            name, dtype, optional=True, default=deepcopy(default), **options
        )

    return field
