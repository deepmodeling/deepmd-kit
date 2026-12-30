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


def safe_for_sqrt(x: Any) -> Any:
    """Safe version of sqrt that has a gradient of 0 at x = 0."""
    xp = array_api_compat.array_namespace(x)
    mask = x > 0.0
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
    mask = xp.sum(xp.square(x), axis=axis, keepdims=True) > 0
    if keepdims:
        mask_squeezed = mask
    else:
        mask_squeezed = xp.squeeze(mask, axis=axis)
    norm = xp.where(
        mask_squeezed,
        xp.linalg.vector_norm(
            xp.where(mask, x, xp.ones_like(x)), axis=axis, keepdims=keepdims, ord=ord
        ),
        xp.zeros_like(mask_squeezed, dtype=x.dtype),
    )
    return xp.astype(norm, dtype) if promote else norm
