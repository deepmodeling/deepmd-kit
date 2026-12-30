# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Sequence,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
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
    points = xp.reshape(x, (x.shape[0], 1))
    table = tables[index]
    return tabulate_fusion(
        table, table_info[index], points, table.shape[1] // 6, angular=angular
    )[:, 0, :]


def tabulate_fusion(
    table: Array,
    table_info: Array,
    em_x: Array,
    last_layer_size: int,
    reference: Array | None = None,
    *,
    angular: bool = False,
) -> Array:
    """Evaluate tabulated embedding-net values with C1 extrapolation."""
    if reference is None:
        xp = array_api_compat.array_namespace(em_x)
        reference = em_x
    else:
        xp = array_api_compat.array_namespace(em_x, reference)
    device = array_api_compat.device(reference)
    table = xp.asarray(table[...], dtype=reference.dtype, device=device)
    table_info = xp.asarray(table_info[...], dtype=reference.dtype, device=device)

    nloc, nnei = em_x.shape[:2]
    xx = xp.reshape(em_x, (nloc, nnei))
    lower = table_info[0]
    upper = table_info[1]
    table_max = table_info[2]
    stride0 = table_info[3]
    stride1 = table_info[4]

    # The fine grid starts at the first row for radial tables. Angular
    # tables prepend a coarse grid from -table_max to lower.
    table_min = -table_max if angular else lower
    lower_idx = xp.astype(xp.floor((lower - table_min) / stride1), xp.int64)
    upper_idx = lower_idx + xp.astype(xp.floor((upper - lower) / stride0), xp.int64)
    # With no radial tail the endpoint belongs to the final fine interval.
    # An angular table always stores a row starting at the upper transition.
    fine = xx < upper
    if not angular:
        fine = fine | (table_max == upper)
    start = xp.where(fine, lower, upper)
    stride = xp.where(fine, stride0, stride1)
    offset = xp.where(fine, lower_idx, upper_idx)
    if angular:
        start = xp.where(xx < lower, table_min, start)
        stride = xp.where(xx < lower, stride1, stride)
        offset = xp.where(xx < lower, xp.zeros_like(offset), offset)

    # Extrapolation uses the tangent of the interval containing the endpoint.
    # A partial coarse interval can end before the final stored row because
    # the grid offsets count whole intervals in each region separately.
    bounded = xp.where(
        xx < table_min, table_min, xp.where(xx < table_max, xx, table_max)
    )
    last_idx = xp.full(xx.shape, table.shape[0] - 1, dtype=xp.int64, device=device)
    table_idx = offset + xp.astype(xp.floor((bounded - start) / stride), xp.int64)
    table_idx = xp.minimum(table_idx, last_idx)
    dx = bounded - (xp.astype(table_idx - offset, reference.dtype) * stride + start)
    extrapolate_delta = xx - bounded

    coeff = xp.take(table, xp.reshape(table_idx, (-1,)), axis=0)
    coeff = xp.reshape(coeff, (nloc, nnei, last_layer_size, 6))
    dx = xp.reshape(dx, (nloc, nnei, 1))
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
    extrapolate_delta = xp.reshape(extrapolate_delta, (nloc, nnei, 1))
    return values + values_grad * extrapolate_delta
