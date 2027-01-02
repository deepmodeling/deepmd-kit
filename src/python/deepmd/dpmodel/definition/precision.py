# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical types for model components and the public array interface."""

from collections.abc import (
    Callable,
)
from functools import (
    wraps,
)
from typing import (
    Any,
    overload,
)

import array_api_compat
import numpy as np

from deepmd.tensors.array_api import (
    Array,
)
from deepmd.tensors.dtypes import (
    FLOAT_TYPES,
    NUMPY_DTYPES,
    NUMPY_NAMES,
    interface_dtype,
    native_dtype,
)

DEFAULT_PRECISION = "float64"
VALID_PRECISION = {"default", *FLOAT_TYPES}

# Interface precision controls coordinates and forces. Total energies retain
# double precision independently of both interface and component precision.
try:
    GLOBAL_NP_FLOAT_PRECISION = interface_dtype(np)
except ValueError as error:
    raise RuntimeError(str(error)) from error
GLOBAL_ENER_FLOAT_PRECISION = np.float64

_ALIASES = {
    "half": "float16",
    "single": "float32",
    "double": "float64",
    "default": GLOBAL_NP_FLOAT_PRECISION.__name__,
}


def get_xp_precision(xp: Any, precision: str) -> Any:
    """Resolve one model precision in an Array API namespace."""
    if precision == "global":
        precision = "default"
    return native_dtype(xp, _ALIASES.get(precision, precision))


PRECISION_DICT = {
    **NUMPY_DTYPES,
    **{alias: NUMPY_DTYPES[name] for alias, name in _ALIASES.items()},
}


def energy_dtype(xp: Any) -> Any:
    """Resolve the fixed accumulation dtype of frame energies and virials."""
    return get_xp_precision(xp, GLOBAL_ENER_FLOAT_PRECISION.__name__)


def validate_model_precision(precision: str) -> None:
    """Model parameters require a floating-point type, including its aliases."""
    if _ALIASES.get(precision, precision) not in FLOAT_TYPES:
        raise ValueError(f"Model precision must be floating point, got {precision!r}.")


def precision_name(precision: str) -> str:
    """Resolve a configured precision to a concrete dtype name for storage."""
    return NUMPY_NAMES[PRECISION_DICT[precision.lower()]]


def coordinate_dtype(xp: Any, dtype: Any) -> Any:
    """Preserve fractional cells and conditions for integral atom positions."""
    return xp.float64 if xp.isdtype(dtype, "integral") else dtype


def is_half_precision(dtype: Any) -> bool:
    """Recognize float16 and bfloat16 across array namespaces."""
    return "float16" in str(dtype)


def get_promoted_dtype(dtype: Any) -> Any:
    """Use float32 for computations and tables with half-precision weights."""
    return np.dtype(np.float32) if is_half_precision(dtype) else dtype


def cast_precision(func: Callable[..., Any]) -> Callable[..., Any]:
    """Cast matching input arrays to component precision and outputs back.

    Only arrays in the respective source precision participate. Index arrays
    and other metadata retain their original types.
    """

    @wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = func(
            self,
            *[safe_cast_array(v, "global", self.precision) for v in args],
            **{
                k: safe_cast_array(v, "global", self.precision)
                for k, v in kwargs.items()
            },
        )
        if isinstance(result, tuple):
            return tuple(safe_cast_array(v, self.precision, "global") for v in result)
        if isinstance(result, dict):
            return {
                k: safe_cast_array(v, self.precision, "global")
                for k, v in result.items()
            }
        return safe_cast_array(result, self.precision, "global")

    return wrapper


@overload
def safe_cast_array(input: Array, from_precision: str, to_precision: str) -> Array: ...
@overload
def safe_cast_array(input: None, from_precision: str, to_precision: str) -> None: ...
def safe_cast_array(
    input: Array | None, from_precision: str, to_precision: str
) -> Array | None:
    """Cast an array only when its dtype matches the source precision."""
    if array_api_compat.is_array_api_obj(input):
        xp = array_api_compat.array_namespace(input)
        if input.dtype == get_xp_precision(xp, from_precision):
            return xp.astype(input, get_xp_precision(xp, to_precision), copy=False)
    return input
