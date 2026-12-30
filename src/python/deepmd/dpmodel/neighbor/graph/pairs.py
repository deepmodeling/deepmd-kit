# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ordered and triangular edge products within each center.

Compact products use the actual row lengths, with memory proportional to
the number of edges and pairs. Their data-dependent lengths are symbolic
under Torch export. The static layout enumerates a fixed square per center
and carries validity in a mask, as required by shape-static tracing.
"""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_hint_dynamic_size,
    xp_index_iota,
    xp_take_along_axis,
    xp_take_rows,
)

from .segment import (
    segment_sum,
)


def expand_ranges(stop: Array, count: Array) -> tuple[Array, Array]:
    """Enumerate consecutive indices from a sequence of variable-length rows.

    Parameters
    ----------
    stop : Array
        Exclusive end index of each row with shape (R,) and dtype int64.
    count : Array
        Number of entries per row with shape (R,) and dtype int64.

    Returns
    -------
    row : Array
        Row indices with shape (P,), where P is the sum of the counts.
    index : Array
        Corresponding indices with shape (P,). Row i contributes the range
        ``[stop[i] - count[i], stop[i])`` in ascending order.
    """
    xp = array_api_compat.array_namespace(count)
    row = xp.repeat(xp_index_iota(count), count)
    xp_hint_dynamic_size(row)
    # Translate flat positions to source indices with one offset per row.
    offset = stop - xp.cumulative_sum(count)
    return row, xp_index_iota(row) + xp_take_rows(offset, row)


def grouped_edge_pairs(query_dst: Array, key_count: Array) -> tuple[Array, Array]:
    """Pair each query edge with the contiguous key row of its center.

    Parameters
    ----------
    query_dst : Array
        Center indices with shape (Q,) in query order.
    key_count : Array
        Number of keys per center with shape (N,) and dtype int64. The
        keys are packed by ascending center, independently of the queries.

    Returns
    -------
    query_edge : Array
        Indices into the query array with shape (P,), in query order.
    key_edge : Array
        Corresponding indices into the key array with shape (P,), in key
        order within each query. Using the same edges for both roles
        includes the diagonal and both orientations.
    """
    xp = array_api_compat.array_namespace(query_dst)
    key_end = xp.cumulative_sum(key_count)
    return expand_ranges(
        xp_take_rows(key_end, query_dst),
        xp_take_rows(key_count, query_dst),
    )


def center_edge_pairs(
    dst: Array,
    edge_mask: Array,
    n_total: int,
    *,
    include_self: bool = True,
    ordered: bool = True,
    static_nnei: int | None = None,
    presorted: bool = False,
) -> tuple[Array, Array, Array]:
    """Enumerate pairs of edges sharing a center.

    Parameters
    ----------
    dst : Array
        (E,) int64 center of each edge (``edge_index[1]``).
    edge_mask : Array
        (E,) bool, real (True) vs padding (False) edges.
    n_total : int
        Number of centers (bounds ``dst``).
    include_self : bool
        Keep the ``m == n`` diagonal (transformer self-attention needs it).
    ordered : bool
        Keep both ``(m, n)`` and ``(n, m)`` (attention: yes, ``q_m . k_n`` is
        not symmetric). ``False`` keeps only ``n >= m`` (with
        ``include_self=False``: ``n > m`` — the angle set).
    static_nnei : int | None
        ``None`` -> compact eager form. Set -> shape-static form assuming the
        center-major layout ``E = n_center * static_nnei``.
    presorted : bool
        Whether the valid edges already have nondecreasing centers.
        Skips sorting in the compact layout. Masked edges may occur anywhere.

    Returns
    -------
    query_edge : Array
        (P,) int64 edge index of the query (``m``).
    key_edge : Array
        (P,) int64 edge index of the key (``n``).
    pair_mask : Array
        (P,) bool; False where either edge is padding or the pair is filtered
        by the ``include_self`` / ``ordered`` policy (shape-static form; the
        compact form drops such pairs and returns all-True).
    """
    xp = array_api_compat.array_namespace(dst)
    if static_nnei is not None:
        dev = array_api_compat.device(dst)
        return _pairs_shape_static(
            xp, dev, dst, edge_mask, static_nnei, include_self, ordered
        )
    return _pairs_compact(xp, dst, edge_mask, n_total, include_self, ordered, presorted)


def _pairs_shape_static(
    xp: Any,
    dev: Any,
    dst: Array,
    edge_mask: Array,
    nn: int,
    include_self: bool,
    ordered: bool,
) -> tuple[Array, Array, Array]:
    e_tot = dst.shape[0]
    # (E, nn): every edge queries the nn slots of its own center block
    eids = xp.arange(e_tot, dtype=xp.int64, device=dev)
    base = (eids // nn) * nn  # start of each edge's center block
    slots = xp.arange(nn, dtype=xp.int64, device=dev)
    q2 = xp.broadcast_to(eids[:, None], (e_tot, nn))
    k2 = base[:, None] + slots[None, :]
    query_edge = xp.reshape(q2, (-1,))
    key_edge = xp.reshape(k2, (-1,))
    pair_mask = xp.take(edge_mask, query_edge, axis=0) & xp.take(
        edge_mask, key_edge, axis=0
    )
    if not include_self:
        pair_mask = pair_mask & (query_edge != key_edge)
    if not ordered:
        pair_mask = pair_mask & (key_edge >= query_edge)
    return query_edge, key_edge, pair_mask


def _pairs_compact(
    xp: Any,
    dst: Array,
    edge_mask: Array,
    n_total: int,
    include_self: bool,
    ordered: bool,
    presorted: bool,
) -> tuple[Array, Array, Array]:
    (edges,) = xp.nonzero(edge_mask)
    xp_hint_dynamic_size(edges)
    centers = xp_take_along_axis(dst, edges, axis=0)
    if not presorted:
        order = xp.argsort(centers, stable=True)
        edges = xp_take_along_axis(edges, order, axis=0)
        centers = xp_take_along_axis(centers, order, axis=0)

    counts = segment_sum(xp.ones_like(centers, dtype=xp.int64), centers, n_total)
    query, key = grouped_edge_pairs(centers, counts)
    if not include_self or not ordered:
        # Stable grouping preserves the original order within each center.
        if ordered:
            keep = query != key
        elif include_self:
            keep = key >= query
        else:
            keep = key > query
        (kept,) = xp.nonzero(keep)
        xp_hint_dynamic_size(kept)
        query = xp_take_along_axis(query, kept, axis=0)
        key = xp_take_along_axis(key, kept, axis=0)
    return (
        xp_take_along_axis(edges, query, axis=0),
        xp_take_along_axis(edges, key, axis=0),
        xp.ones_like(query, dtype=xp.bool),
    )
