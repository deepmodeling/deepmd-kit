# SPDX-License-Identifier: LGPL-3.0-or-later
"""Functions with finite derivatives at masked singularities.

The inactive branch of ``where`` can still contribute a nonfinite derivative.
Substituting a regular input before evaluating that branch avoids multiplying
an infinite derivative by a zero gradient.
"""

from typing import (
    Any,
)

import array_api_compat

from deepmd.dpmodel.definition.precision import (
    is_half_precision,
)


def safe_for_sqrt(x: Any) -> Any:
    """Safe version of sqrt that has a gradient of 0 at x = 0."""
    xp = array_api_compat.array_namespace(x)
    mask = x != 0.0
    return xp.where(mask, xp.sqrt(xp.where(mask, x, xp.ones_like(x))), xp.zeros_like(x))


def safe_for_vector_norm(
    x: Any, /, *, axis: Any | None = None, keepdims: bool = False, ord: Any = 2
) -> Any:
    """Compute the vector norm with zero gradient at the origin."""
    xp = array_api_compat.array_namespace(x)
    dtype = x.dtype
    # A representable half-precision displacement can have a zero square.
    promote = dtype == getattr(xp, "float16", None)
    if promote:
        x = xp.astype(x, xp.float32)
    mask = xp.any(x != 0, axis=axis, keepdims=True)
    norm = xp.linalg.vector_norm(
        xp.where(mask, x, xp.ones_like(x)), axis=axis, keepdims=keepdims, ord=ord
    )
    norm = xp.where(xp.reshape(mask, norm.shape), norm, xp.zeros_like(norm))
    return xp.astype(norm, dtype) if promote else norm


def safe_norm(x: Any, eps: float = 1e-7) -> Any:
    """
    Compute vector norm with smooth epsilon regularization.

    Uses float32 for computation when input is fp16/bf16.

    Parameters
    ----------
    x : Array
        Vectors with shape (..., D).
    eps : float
        Lower bound for the norm.

    Returns
    -------
    Array
        Regularized norms with shape (..., 1).
    """
    xp = array_api_compat.array_namespace(x)
    in_dtype = x.dtype
    promote = is_half_precision(in_dtype)
    if promote:
        x = xp.astype(x, xp.float32)
    eps_sq = float(eps) * float(eps)
    norm = xp.sqrt(xp.sum(x * x, axis=-1, keepdims=True) + eps_sq)
    if promote:
        norm = xp.astype(norm, in_dtype)
    return norm
