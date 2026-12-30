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

from deepmd.common import (
    VALID_ACTIVATION,
    VALID_PRECISION,
)

ACTIVATION_FN_DICT = dict.fromkeys(sorted(VALID_ACTIVATION))
PRECISION_DICT = dict.fromkeys(sorted(VALID_PRECISION))


def list_to_doc(xx: Iterable[Any]) -> str:
    return ", ".join(f'"{item}"' for item in xx) + "."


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
