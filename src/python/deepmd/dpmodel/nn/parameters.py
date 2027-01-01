# SPDX-License-Identifier: LGPL-3.0-or-later
"""Serialization of named trainable arrays on native modules."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.binding import (
    set_parameter,
)
from deepmd.dpmodel.precision import (
    PRECISION_DICT,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        NativeOP,
    )


def variables_with_prefix(
    variables: dict[str, np.ndarray], prefix: str
) -> dict[str, np.ndarray]:
    """Extract a child module's variables relative to its checkpoint prefix."""
    return {
        key[len(prefix) :]: value
        for key, value in variables.items()
        if key.startswith(prefix)
    }


def serialize_parameters(module: NativeOP) -> dict[str, np.ndarray]:
    """Collect the active learned arrays using their optimizer names."""
    return {
        name: to_numpy_array(value)
        for name in module.parameter_names
        if (value := getattr(module, name)) is not None
    }


def restore_parameters(module: NativeOP, values: dict[str, Any]) -> None:
    """Require a complete set of learned arrays with the declared shapes."""
    names = {k for k in module.parameter_names if getattr(module, k) is not None}
    owner = type(module).__name__
    if set(values) != names:
        raise ValueError(
            f"Invalid parameters for {owner}: missing {sorted(names - values.keys())}, "
            f"unexpected {sorted(values.keys() - names)}."
        )
    for name, value in values.items():
        shape = tuple(getattr(module, name).shape)
        if np.shape(value) != shape:
            raise ValueError(
                f"Invalid shape for {owner}.{name}: expected {shape}, got {np.shape(value)}."
            )
        set_parameter(
            module,
            name,
            np.array(value, dtype=PRECISION_DICT[module.precision], copy=True),
            trainable=module.trainable,
        )
