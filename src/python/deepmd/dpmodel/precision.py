# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical types for model components and the public array interface."""

import os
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
import ml_dtypes
import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
)

DEFAULT_PRECISION = "float64"
_FLOAT_TYPES = ("float16", "bfloat16", "float32", "float64")
_NATIVE_TYPES = (*_FLOAT_TYPES, "int32", "int64", "bool")
VALID_PRECISION = {"default", *_FLOAT_TYPES}

# Interface precision controls coordinates and forces. Total energies retain
# double precision independently of both interface and component precision.
_interface = os.environ.get("DP_INTERFACE_PREC", "high").lower()
if _interface not in ("high", "", "low"):
    raise RuntimeError(f"DP_INTERFACE_PREC must be high or low, got {_interface!r}.")
GLOBAL_NP_FLOAT_PRECISION = np.float32 if _interface == "low" else np.float64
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
    name = _ALIASES.get(precision, precision)
    if name == "bool" and xp is np:
        return np.bool_
    if name == "bfloat16":
        return getattr(xp, name, ml_dtypes.bfloat16)
    if name not in _NATIVE_TYPES:
        raise ValueError(f"unsupported precision {precision} for {xp}")
    return getattr(xp, name)


def precision_maps(xp: Any) -> tuple[dict[str, Any], dict[Any, str]]:
    """Map precision names to native dtypes and dtypes to canonical names."""
    types = {name: get_xp_precision(xp, name) for name in _NATIVE_TYPES}
    names = {dtype: name for name, dtype in types.items()}
    types.update({alias: types[name] for alias, name in _ALIASES.items()})
    return types, names


PRECISION_DICT, RESERVED_PRECISION_DICT = precision_maps(np)


def validate_model_precision(precision: str) -> None:
    """Model parameters require a floating-point type, including its aliases."""
    if _ALIASES.get(precision, precision) not in _FLOAT_TYPES:
        raise ValueError(f"Model precision must be floating point, got {precision!r}.")


def is_real_dtype(dtype: np.dtype) -> bool:
    """Accept real numeric arrays, including NumPy's extension type for bfloat16."""
    return dtype.kind in "iuf" or dtype == ml_dtypes.bfloat16


def is_real_scalar(value: object) -> bool:
    """Check input values before array promotion can turn flags into numbers."""
    return type(value) in (int, float) or (
        isinstance(value, np.generic) and is_real_dtype(value.dtype)
    )


def numpy_dtype(array: Array) -> np.dtype:
    """Return a buffer's host dtype without transferring any values."""
    if array_api_compat.is_numpy_array(array):
        return array.dtype
    _, names = precision_maps(array_api_compat.array_namespace(array))
    return np.dtype(PRECISION_DICT[names[array.dtype]])


def precision_name(precision: str) -> str:
    """Resolve a configured precision to a concrete dtype name for storage."""
    return RESERVED_PRECISION_DICT[PRECISION_DICT[precision.lower()]]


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
