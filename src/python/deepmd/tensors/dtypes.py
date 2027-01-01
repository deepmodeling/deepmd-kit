# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numeric input types and interface precision."""

import math
import os
from typing import (
    Any,
)

import ml_dtypes
import numpy as np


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
