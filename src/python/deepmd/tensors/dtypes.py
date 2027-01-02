# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numeric input types and interface precision."""

import math
import os
from typing import (
    Any,
)

import array_api_compat
import ml_dtypes
import numpy as np

FLOAT_TYPES = ("float16", "bfloat16", "float32", "float64")
_NATIVE_TYPES = (*FLOAT_TYPES, "int32", "int64", "bool")


def native_dtype(xp: Any, name: str) -> Any:
    """Resolve a concrete scalar type in an Array API namespace."""
    if name == "bool" and xp is np:
        return np.bool_
    if name == "bfloat16":
        return getattr(xp, name, ml_dtypes.bfloat16)
    if name not in _NATIVE_TYPES:
        raise ValueError(f"unsupported precision {name} for {xp}")
    return getattr(xp, name)


NUMPY_DTYPES = {name: native_dtype(np, name) for name in _NATIVE_TYPES}
NUMPY_NAMES = {dtype: name for name, dtype in NUMPY_DTYPES.items()}


def numpy_dtype(array: Any) -> np.dtype:
    """Return a buffer's host dtype without transferring any values."""
    if array_api_compat.is_numpy_array(array):
        return array.dtype
    xp = array_api_compat.array_namespace(array)
    for name, dtype in NUMPY_DTYPES.items():
        if array.dtype == native_dtype(xp, name):
            return np.dtype(dtype)
    raise ValueError(f"Unsupported array dtype {array.dtype}.")


def interface_dtype(xp: Any) -> Any:
    """Resolve the coordinate and force dtype when binding an interface."""
    precision = os.environ.get("DP_INTERFACE_PREC", "high").lower()
    if precision in ("high", ""):
        return xp.float64
    if precision == "low":
        return xp.float32
    raise ValueError(f"DP_INTERFACE_PREC must be high or low, got {precision!r}.")


def is_real_dtype(dtype: np.dtype) -> bool:
    """Accept integer and real floating arrays, including bfloat16."""
    return dtype.kind in "iuf" or dtype == ml_dtypes.bfloat16


def is_real_scalar(value: object) -> bool:
    """Check array elements before promotion can turn flags into numbers."""
    if isinstance(value, np.generic):
        return is_real_dtype(value.dtype)
    return type(value) in (int, float)


def is_finite_number(value: object) -> bool:
    """Require a finite real coefficient, excluding flags and time intervals."""
    if not is_real_scalar(value):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False
