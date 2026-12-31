# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numeric input types before conversion to a model or interface precision."""

import math
from numbers import (
    Real,
)

import ml_dtypes
import numpy as np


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
    return (
        isinstance(value, Real)
        and not isinstance(value, (bool, np.timedelta64))
        and math.isfinite(value)
    )
