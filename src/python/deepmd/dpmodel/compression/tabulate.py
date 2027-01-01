# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Sequence,
)

import array_api_compat

from deepmd.dpmodel.definition.precision import (
    is_half_precision,
)
from deepmd.tensors.array_api import (
    Array,
    xp_asarray_nodetach,
)


def tabulate_points(
    tables: Sequence[Array],
    table_info: Sequence[Array],
    x: Array,
    *,
    index: int = 0,
    angular: bool = False,
) -> Array:
    """Evaluate tabulated embeddings for a flat stream of edges or edge pairs.

    Parameters
    ----------
    tables
        Quintic coefficient tables, each with shape (nspline, width * 6).
    table_info
        Interpolation bounds and strides in the same network order.
    x
        Scalar inputs with shape (npoints,) or (npoints, 1).
    index
        Embedding network index.
    angular
        Whether the table includes coarse intervals below the fine grid.

    Returns
    -------
    Array
        Embeddings with shape (npoints, width).
    """
    xp = array_api_compat.array_namespace(x)
    device = array_api_compat.device(x)
    xx = xp.reshape(x, (x.shape[0],))
    if is_half_precision(x.dtype):
        xx = xp.astype(xx, xp.float32)
    table = xp_asarray_nodetach(xp, tables[index], dtype=xx.dtype, device=device)
    info = xp_asarray_nodetach(xp, table_info[index], device=device)

    lower, upper, table_max, stride0, stride1 = (info[i] for i in range(5))

    # Match spline::Layout in the stored grid precision. Casting the bounds
    # before truncation can shift a segment or add an unreachable endpoint row.
    table_min = -table_max if angular else lower
    zero = xp.zeros((), dtype=xp.int64, device=device)
    first = (
        xp.astype(xp.trunc((lower - table_min) / stride1), xp.int64)
        if angular
        else zero
    )
    count = xp.astype(xp.trunc((upper - lower) / stride0), xp.int64)

    # With no radial tail (table_max <= upper) every point uses the fine
    # region. An angular table always stores a row starting at upper.
    upper_span = xp.nextafter(table_max, table_min) - upper
    upper_stride = stride1
    if not angular:
        fine_only = table_max <= upper
        upper_span = xp.where(fine_only, table_max - lower, upper_span)
        upper_stride = xp.where(fine_only, stride0, stride1)
    tail = xp.astype(xp.trunc(upper_span / upper_stride), xp.int64)

    # Locate points without rounding either coordinates or knots to a lower
    # precision. Only the polynomial and extrapolation use the output dtype.
    if info.dtype != xx.dtype:
        if not angular:
            # A fine-only grid can end before the upper transition.
            count = xp.where(fine_only, xp.minimum(count, tail + 1), count)
        dtype = xp.result_type(xx.dtype, info.dtype)
        bounds = xp.astype(info, dtype, copy=False)
        lower, upper, table_max, stride0, stride1 = (bounds[i] for i in range(5))
        table_min = -table_max if angular else lower
        xx = xp_asarray_nodetach(xp, xx, dtype=dtype, device=device)
    fine = xx < upper
    if not angular:
        fine = fine | fine_only
    upper_idx = first + count if angular else count
    start = xp.where(fine, lower, upper)
    stride = xp.where(fine, stride0, stride1)
    offset = xp.where(fine, first, upper_idx)
    limit = xp.where(fine, xp.maximum(count - 1, zero), tail)
    if angular:
        below_lower = xx < lower
        start = xp.where(below_lower, table_min, start)
        stride = xp.where(below_lower, stride1, stride)
        offset = xp.where(below_lower, zero, offset)
        limit = xp.where(below_lower, xp.maximum(first - 1, zero), limit)

    # Extrapolation uses the tangent at the clamped endpoint in the interval
    # determined by table_info, independent of trailing storage rows.
    bounded = xp.where(
        xx < table_min, table_min, xp.where(xx < table_max, xx, table_max)
    )
    local_idx = xp.minimum(
        xp.astype(xp.trunc((bounded - start) / stride), xp.int64),
        limit,
    )
    table_idx = offset + local_idx
    dx = bounded - (xp.astype(local_idx, xx.dtype) * stride + start)
    extrapolate_delta = xx - bounded
    if xx.dtype != table.dtype:
        dx = xp.astype(dx, table.dtype)
        extrapolate_delta = xp.astype(extrapolate_delta, table.dtype)

    coeff = xp.take(table, table_idx, axis=0)
    coeff = xp.reshape(coeff, (xx.shape[0], table.shape[1] // 6, 6))
    dx = dx[:, None]
    values = (
        coeff[..., 0]
        + (
            coeff[..., 1]
            + (
                coeff[..., 2]
                + (coeff[..., 3] + (coeff[..., 4] + coeff[..., 5] * dx) * dx) * dx
            )
            * dx
        )
        * dx
    )
    values_grad = (
        coeff[..., 1]
        + (
            2 * coeff[..., 2]
            + (3 * coeff[..., 3] + (4 * coeff[..., 4] + 5 * coeff[..., 5] * dx) * dx)
            * dx
        )
        * dx
    )
    result = values + values_grad * extrapolate_delta[:, None]
    return xp.astype(result, x.dtype, copy=False)
