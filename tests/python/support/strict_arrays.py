# SPDX-License-Identifier: LGPL-3.0-or-later
"""Array API fixtures for the native model implementation."""

from typing import (
    Any,
)

import array_api_strict
import numpy as np

from deepmd.dpmodel.array_api import (
    NativeOP,
)
from deepmd.dpmodel.nn.network import (
    NetworkCollection,
)


def strict_array_api() -> array_api_strict.ArrayAPIStrictFlags:
    """Scope the model tests to the supported Array API version."""
    return array_api_strict.ArrayAPIStrictFlags(api_version="2024.12")


def convert_array_api_strict_value(value: Any) -> Any:
    """Convert a fresh dpmodel fixture's array state in place.

    Some components, including type embeddings, select the array namespace
    from their weights. Inputs alone cannot exercise these strict operations.
    """
    if isinstance(value, np.ndarray):
        return array_api_strict.asarray(value)
    if isinstance(value, list):
        for i, item in enumerate(value):
            value[i] = convert_array_api_strict_value(item)
    elif isinstance(value, (NativeOP, NetworkCollection)):
        for name, item in vars(value).items():
            converted = convert_array_api_strict_value(item)
            if converted is not item:
                setattr(value, name, converted)
    return value
