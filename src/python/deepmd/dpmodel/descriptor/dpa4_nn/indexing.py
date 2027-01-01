# SPDX-License-Identifier: LGPL-3.0-or-later
"""
SO(3) packed-index and projection helpers for DPA4/SeZM.

This module defines the packed `(l, m)` indexing helpers and the projection
utilities used by the SeZM equivariant operators.
"""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    xp_asarray_nodetach,
)


def get_so3_dim_of_lmax(lmax: int) -> int:
    """
    Return SO(3) representation dimension for given lmax.

    The dimension equals::

        sum_{l<=lmax} (2l+1) = (lmax+1)^2

    which is the number of spherical harmonics basis functions.

    Parameters
    ----------
    lmax
        Maximum spherical harmonic degree.

    Returns
    -------
    int
        The SO(3) dimension D = (lmax+1)^2.
    """
    return int((int(lmax) + 1) ** 2)


def map_degree_idx(lmax: int) -> np.ndarray:
    """
    Build degree (l) index for each position in the packed (l, m) layout.

    For each spherical harmonic coefficient position in the packed tensor,
    returns the corresponding angular momentum quantum number l.

    Examples
    --------
    For lmax=2, the packed layout has D=9 positions:
    - Position 0: l=0, m=0
    - Positions 1-3: l=1, m=-1,0,+1
    - Positions 4-8: l=2, m=-2,-1,0,+1,+2

    Returns: [0, 1,1,1, 2,2,2,2,2]

    Parameters
    ----------
    lmax
        Maximum angular momentum degree.

    Returns
    -------
    np.ndarray
        Integer array with shape (D,), where D=(lmax+1)^2.
        Each element is the l value for that position.
    """
    lmax = int(lmax)
    counts = np.array(
        [2 * degree + 1 for degree in range(lmax + 1)],
        dtype=np.int64,
    )
    return np.repeat(np.arange(lmax + 1, dtype=np.int64), counts)


def build_gie_zonal_index(lmax: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build node-level packed indices for GIE zonal coupling.

    The returned arrays are aligned row-wise for every non-scalar packed
    coefficient in the node representation. They select the local ``m=0`` column
    of the matching degree from ``Dt_full`` or an equivalent zonal coupling table.

    Parameters
    ----------
    lmax
        Maximum node degree used by the geometric initial embedding.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(node_row_index, node_zonal_m0_col_index, node_radial_l_index)``.
        The first two index packed SO(3) rows/columns; the last one indexes
        radial features with degree slots ``l=1..lmax`` stored as ``0..lmax-1``.
    """
    lmax_i = int(lmax)
    ebed_dim = get_so3_dim_of_lmax(lmax_i)
    if lmax_i == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty

    packed_degree_by_row = map_degree_idx(lmax_i)
    node_row_index = np.arange(1, ebed_dim, dtype=np.int64)
    node_degree_by_row = packed_degree_by_row[1:]
    node_zonal_m0_col_index = node_degree_by_row * (node_degree_by_row + 1)
    node_radial_l_index = node_degree_by_row - 1
    return node_row_index, node_zonal_m0_col_index, node_radial_l_index


def project_wigner(
    matrix: Any,
    coeff_index_m: Any,
    cache: dict[str, Any] | None,
    lmax: int,
    mmax: int,
    *,
    axis: int,
) -> Any:
    """Project one axis of a packed Wigner matrix into the reduced m-major layout.

    Forward rotation selects rows (axis 1) of D. Inverse rotation selects
    columns (axis 2) of its supplied transpose. Each direction has a separate
    cache keyed by the two angular limits. Pass None to disable reuse.

    For lmax=2 and mmax=1, both projections select [0, 2, 6, 1, 5, 3, 7]
    along their respective axes and retain all nine entries of the other axis.
    """
    key = f"{lmax}:{mmax}"
    if cache is not None and key in cache:
        return cache[key]
    xp = array_api_compat.array_namespace(matrix)
    index = xp_asarray_nodetach(
        xp, coeff_index_m, device=array_api_compat.device(matrix)
    )
    size = get_so3_dim_of_lmax(lmax)
    projection = xp.take(matrix[:, :size, :size], index, axis=axis)
    if cache is not None:
        cache[key] = projection
    return projection


def resolve_mmax(lmax: int, mmax: int | None) -> int:
    """Resolve the retained order for a nonnegative maximum degree."""
    if lmax < 0:
        raise ValueError("`lmax` must be non-negative")
    order = int(lmax if mmax is None else mmax)
    if order < 0:
        raise ValueError("`mmax` must be non-negative")
    if order > lmax:
        raise ValueError("`mmax` must be <= `lmax`")
    return order


def so3_packed_index(degree: int, m: int) -> int:
    """
    Compute packed (l, m) index for real spherical harmonics layout.

    The packed layout is l-primary with m ordered as ``-l..+l`` inside each l-block.
    The index formula is::

        idx(l, m) = l^2 + l + m

    Parameters
    ----------
    degree
        Degree l.
    m
        Order m, must satisfy ``-l <= m <= l``.

    Returns
    -------
    int
        Packed index.
    """
    degree = int(degree)
    m = int(m)
    return degree * degree + degree + m


def build_l_major_index(lmax: int, mmax: int) -> np.ndarray:
    """
    Build coefficient indices for l-major layout truncated by mmax.

    The returned indices select coefficients with ``|m| <= min(mmax, l)`` in the
    standard packed (l, m) layout. The order is l-major:

    - l = 0..lmax
    - within each l, m = -min(mmax, l) .. +min(mmax, l)

    Parameters
    ----------
    lmax
        Maximum degree.
    mmax
        Maximum order (|m|). Must satisfy ``0 <= mmax <= lmax``.

    Returns
    -------
    np.ndarray
        Long array of indices with shape (D_m_trunc,), selecting coefficients
        from the full packed layout with D=(lmax+1)^2, where D_m_trunc is
        the number of coefficients kept under ``|m| <= min(mmax, l)``.

    Examples
    --------
    For lmax=2, mmax=1:
    - Full packed layout: l=0(0), l=1(1-3), l=2(4-8)
    - Truncated by mmax=1: skip (l=2, m=±2) at indices 4,8
    - Returns: [0, 1, 2, 3, 5, 6, 7]
    """
    lmax_i = int(lmax)
    mmax_i = resolve_mmax(lmax_i, mmax)

    indices: list[int] = []
    for degree in range(lmax_i + 1):
        m_keep = min(mmax_i, degree)
        for m in range(-m_keep, m_keep + 1):
            indices.append(so3_packed_index(degree, m))
    return np.array(indices, dtype=np.int64)


def _order_blocks(lmax: int, mmax: int) -> list[tuple[int, int, int, int]]:
    """Return (signed order, first row, first shared slot, degree count)."""
    blocks = []
    row = slot = 0
    for m in range(mmax + 1):
        count = lmax - m + 1
        for order in (-m, m) if m else (0,):
            blocks.append((order, row, slot, count))
            row += count
        slot += count * count
    return blocks


def compact_degree_kernel_blocks(lmax: int, mmax: int) -> list[tuple[int, int, int]]:
    """Return (first row, first slot, degree count) for each signed order.

    The two signs of each nonzero order share the same square kernel.
    Coefficients follow the m-major order 0, -1, +1, -2, +2, ...
    """
    return [(row, slot, count) for _, row, slot, count in _order_blocks(lmax, mmax)]


def compact_degree_kernel_entries(
    lmax: int, mmax: int
) -> list[tuple[int, int, int, int, int]]:
    """Enumerate dense entries of the compact per-order degree kernel.

    The ``m = 0`` block comes first, followed by each ``|m| > 0`` block whose
    negative- and positive-order rows share the same compact slots.

    Returns
    -------
    list[tuple[int, int, int, int, int]]
        Entries ``(slot, l_in, l_out, row_in, row_out)`` indexing the m-major
        reduced layout.
    """
    entries: list[tuple[int, int, int, int, int]] = []
    for row, slot, count in compact_degree_kernel_blocks(lmax, mmax):
        first_degree = lmax + 1 - count
        entries.extend(
            (slot + i * count + o, first_degree + i, first_degree + o, row + i, row + o)
            for i in range(count)
            for o in range(count)
        )
    return entries


def compact_degree_kernel_size(lmax: int, mmax: int) -> int:
    """Count independent degree pairs, sharing the two signs of each order."""
    _, _, slot, count = _order_blocks(lmax, mmax)[-1]
    return slot + count * count


def build_m_major_index(lmax: int, mmax: int) -> np.ndarray:
    """
    Build coefficient indices for m-major layout truncated by mmax.

    This layout minimizes rotation cost and avoids gather-heavy indexing:

    - m = 0: l = 0..lmax (single coefficient per l)
    - for each m = 1..mmax:
        - negative part: l = m..lmax, coefficient (l, -m)
        - positive part: l = m..lmax, coefficient (l, +m)

    Parameters
    ----------
    lmax
        Maximum degree.
    mmax
        Maximum order (|m|). Must satisfy ``0 <= mmax <= lmax``.

    Returns
    -------
    np.ndarray
        Long array of indices with shape (D_m_trunc,), selecting coefficients
        from the full packed layout with D=(lmax+1)^2, where D_m_trunc is
        the number of coefficients kept under ``|m| <= min(mmax, l)``.

    Examples
    --------
    For lmax=2, mmax=1:
    - m=0 group: (l=0,m=0)→0, (l=1,m=0)→2, (l=2,m=0)→6
    - m=1 neg group: (l=1,m=-1)→1, (l=2,m=-1)→5
    - m=1 pos group: (l=1,m=+1)→3, (l=2,m=+1)→7
    - Returns: [0, 2, 6, 1, 5, 3, 7]
    """
    lmax_i = int(lmax)
    mmax_i = resolve_mmax(lmax_i, mmax)

    return np.array(
        [
            so3_packed_index(degree, order)
            for order, _, _, count in _order_blocks(lmax_i, mmax_i)
            for degree in range(lmax_i + 1 - count, lmax_i + 1)
        ],
        dtype=np.int64,
    )


def coefficient_layout(
    lmax: int, mmax: int, *, m_major: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return packed column indices and the degree of each selected column."""
    columns = build_m_major_index if m_major else build_l_major_index
    indices = columns(lmax, mmax)
    return indices, map_degree_idx(lmax)[indices]


def build_m_major_l_index(lmax: int, mmax: int) -> np.ndarray:
    """Return the degree of each retained coefficient in m-major order."""
    return coefficient_layout(lmax, mmax, m_major=True)[1]


def expand_degree_axis(
    values: Any,
    lmax: int,
    mmax: int | None,
    *,
    axis: int,
    scalar: bool = True,
) -> Any:
    """Broadcast degree features into the packed coefficient layout.

    Parameters
    ----------
    values : Array
        Features whose selected axis contains consecutive degrees, with
        shape (..., lmax + 1, ...) if ``scalar`` and (..., lmax, ...) otherwise.
    lmax : int
        Maximum degree.
    mmax : int or None
        Maximum order in the reduced m-major layout. ``None`` selects the
        full l-major layout, repeating each degree over its 2l+1 orders.
    axis : int
        Degree axis in ``values``.
    scalar : bool, default True
        Whether the input and output contain the l=0 component.

    Returns
    -------
    Array
        Features expanded along the coefficient axis. Contiguous slices and
        broadcasts express the repeated blocks directly, so their adjoints
        reduce those blocks without indexed scatter operations.
    """
    xp = array_api_compat.array_namespace(values)
    first_degree = 0 if scalar else 1

    def degree_slice(start: int, stop: int) -> Any:
        key = [slice(None)] * values.ndim
        key[axis] = slice(start - first_degree, stop - first_degree)
        return values[tuple(key)]

    if mmax is not None:
        blocks = [values]
        for order in range(1, mmax + 1):
            block = degree_slice(order, lmax + 1)
            blocks.extend((block, block))
    else:
        blocks = []
        for degree in range(first_degree, lmax + 1):
            shape = list(values.shape)
            shape[axis] = 2 * degree + 1
            blocks.append(xp.broadcast_to(degree_slice(degree, degree + 1), shape))
    return xp.concat(blocks, axis=axis) if blocks else values


def build_rotate_inv_rescale(
    lmax: int,
    mmax: int,
    degree_index: np.ndarray,
) -> np.ndarray:
    """
    Return one scale factor per entry in degree_index, in the same order.

    SO2Convolution applies these factors to the full packed coefficients
    after inverse rotation.

    When ``mmax < lmax``, the reduced local layout keeps only ``2*mmax+1`` orders
    for each degree ``l > mmax``. The inverse rotation rescales those truncated
    degrees by ``sqrt((2*l+1)/(2*mmax+1))`` so the reduced representation matches
    the amplitude expected by the full SO(3) basis.

    Parameters
    ----------
    lmax
        Maximum degree.
    mmax
        Maximum order (|m|). Must satisfy ``0 <= mmax <= lmax``.
    degree_index
        Degrees in the target coefficient layout with shape (D,).

    Returns
    -------
    np.ndarray
        Scale factors with shape (D,).
    """
    lmax_i = int(lmax)
    mmax_i = resolve_mmax(lmax_i, mmax)

    degrees = np.asarray(degree_index, dtype=np.int64)
    rescale = np.ones(degrees.shape[0], dtype=np.float64)
    if mmax_i == lmax_i:
        return rescale

    mask = degrees > mmax_i
    if mask.any():
        denom = float(2 * mmax_i + 1)
        degree_values = degrees[mask].astype(np.float64)
        rescale[mask] = np.sqrt((2.0 * degree_values + 1.0) / denom)
    return rescale
