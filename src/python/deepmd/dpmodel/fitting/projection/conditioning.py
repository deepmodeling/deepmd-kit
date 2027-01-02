# SPDX-License-Identifier: LGPL-3.0-or-later
import math
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_asarray_nodetach,
)


def fold_case_columns(layer: NativeLayer, case: np.ndarray) -> int:
    """Absorb constant trailing input columns into a projection's bias."""
    weight = to_numpy_array(layer.w)
    kept = weight.shape[0] - case.size
    offset = case.astype(np.float64) @ weight[kept:].astype(np.float64)
    if layer.b is not None:
        offset += to_numpy_array(layer.b).astype(np.float64)
    layer.set_weight("b", offset.astype(weight.dtype))
    layer.set_weight("w", weight[:kept].copy())
    return kept


def resolve_default_fparam(
    configured: list[float] | None, stored: Array | None
) -> list[float] | None:
    """Retain the configured precision when it reproduces the stored values."""
    if stored is not None:
        values = to_numpy_array(stored)
        if configured is None or not np.array_equal(
            values, np.asarray(configured, dtype=values.dtype)
        ):
            return values.tolist()
    return None if configured is None else list(configured)


def fitting_input_width(
    dim_descrpt: int,
    numb_fparam: int,
    numb_aparam: int,
    dim_case_embd: int,
    *,
    use_aparam_as_mask: bool,
    case_film_embd: bool,
) -> int:
    """Count the columns supplied to the first fitting projection."""
    return (
        dim_descrpt
        + numb_fparam
        + (0 if use_aparam_as_mask else numb_aparam)
        + (0 if case_film_embd else dim_case_embd)
    )


def normalize_condition(
    xp: Any,
    dtype: Any,
    device: Any,
    name: str,
    values: Array,
    avg: Array,
    inv_std: Array,
    shape: tuple[int, ...],
) -> Array:
    """Reshape and standardize a condition on the descriptor device."""
    # Conditions can be integers, and a portable head can hold NumPy
    # statistics while the descriptor belongs to a different backend.
    values = xp_asarray_nodetach(xp, values, dtype=dtype, device=device)
    if math.prod(values.shape) != math.prod(shape):
        raise ValueError(
            f"Expected input {name} compatible with {shape}, got {values.shape}."
        )
    mean = xp_asarray_nodetach(xp, avg, dtype=dtype, device=device)
    scale = xp_asarray_nodetach(xp, inv_std, dtype=dtype, device=device)
    return (xp.reshape(values, shape) - mean) * scale
