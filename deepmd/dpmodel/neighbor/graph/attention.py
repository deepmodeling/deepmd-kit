# SPDX-License-Identifier: LGPL-3.0-or-later
"""Block products for self-attention over ragged neighborhoods."""

from typing import (
    NamedTuple,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_hint_dynamic_size,
    xp_index_iota,
    xp_take_rows,
)

from .pairs import (
    expand_ranges,
)
from .segment import (
    segment_softmax,
    segment_sum,
)

_BLOCK_SIZE = 48


class AttentionTiles(NamedTuple):
    """Ordered edge pairs represented by blocks of queries and keys.

    Each tile stores keys along rows and queries along columns. For a block
    of queries, the columns line up across all its key tiles. A segmented
    softmax can therefore reduce the key axis for all columns at once.
    """

    degree: Array
    rows: Array
    q: Array
    k: Array
    valid: Array
    segment_ids: Array

    def query(self, values: Array) -> Array:
        """Broadcast one scalar per query over its keys."""
        xp = array_api_compat.array_namespace(values)
        return xp.reshape(xp_take_rows(values, self.q), (-1, 1, _BLOCK_SIZE))

    def key(self, values: Array) -> Array:
        """Broadcast one scalar per key over its queries."""
        xp = array_api_compat.array_namespace(values)
        return xp.reshape(xp_take_rows(values, self.k), (-1, _BLOCK_SIZE, 1))

    def dot(self, query: Array, key: Array) -> Array:
        """Contract the feature axis without expanding vectors per pair."""
        xp = array_api_compat.array_namespace(query)
        shape = (-1, _BLOCK_SIZE, query.shape[-1])
        q = xp.reshape(xp_take_rows(query, self.q), shape)
        k = xp.reshape(xp_take_rows(key, self.k), shape)
        return k @ xp.permute_dims(q, (0, 2, 1))

    def softmax(
        self,
        logits: Array,
        *,
        vacant_count: Array | None = None,
        phantom_logit: float = 0.0,
    ) -> Array:
        """Normalize over all keys of a query, including its vacant slots."""
        xp = array_api_compat.array_namespace(logits)
        if vacant_count is not None:
            vacant_count = xp.reshape(
                xp_take_rows(vacant_count, self.rows), (-1, _BLOCK_SIZE)
            )
        # Tile boundaries and cross-center pairs carry no physical weight.
        logits = xp.where(self.valid, logits, -xp.inf)
        weight = segment_softmax(
            xp.reshape(logits, (-1, _BLOCK_SIZE)),
            self.segment_ids,
            self.rows.shape[0] // _BLOCK_SIZE,
            vacant_count=vacant_count,
            phantom_logit=phantom_logit,
        )
        return xp.reshape(weight, logits.shape)

    def combine(self, weight: Array, value: Array) -> Array:
        """Sum partial weighted values from all key tiles of each query."""
        xp = array_api_compat.array_namespace(value)
        width = value.shape[-1]
        v = xp.reshape(xp_take_rows(value, self.k), (-1, _BLOCK_SIZE, width))
        partial = xp.permute_dims(weight, (0, 2, 1)) @ v
        return segment_sum(xp.reshape(partial, (-1, width)), self.q, value.shape[0])


def attention_tiles(
    dst: Array, active: Array, n_total: int, *, presorted: bool
) -> AttentionTiles:
    """Pack active edges into consecutive query blocks shared by all layers.

    Parameters
    ----------
    dst
        Center indices with shape (E,).
    active
        Boolean mask with shape (E,) selecting queries and keys.
    n_total
        Number of centers, including empty neighborhoods.
    presorted
        Whether active edges already have nondecreasing center indices.
    """
    xp = array_api_compat.array_namespace(dst)
    (edges,) = xp.nonzero(active)
    xp_hint_dynamic_size(edges)
    if not presorted:
        order = xp.argsort(xp_take_rows(dst, edges), stable=True)
        edges = xp_take_rows(edges, order)
    degree = segment_sum(xp.astype(active, xp.int64), dst, n_total)
    end = xp.cumulative_sum(degree)

    # Short neighborhoods share a block. Only the last query block can be
    # incomplete. Repeating its last center preserves the key range below.
    size = _BLOCK_SIZE
    col = xp.arange(size, dtype=xp.int64, device=array_api_compat.device(dst))
    pos = xp.reshape(xp_index_iota(edges)[::size, None] + col, (-1,))
    valid = pos < edges.shape[0]
    index = xp.where(valid, pos, xp.full_like(pos, edges.shape[0] - 1))
    rows = xp_take_rows(edges, index)
    centers = xp.reshape(xp_take_rows(dst, rows), (-1, size))

    # Sorted centers make the union of all required key ranges contiguous.
    # Its endpoints are the start of the first and the end of the last row.
    start = xp_take_rows(end - degree, centers[:, 0])
    stop = xp_take_rows(end, centers[:, -1])
    count = (stop - start + size - 1) // size
    query, key = expand_ranges(count, count)
    offset = xp_take_rows(start, query) + key * size
    pos = offset[:, None] + col
    key_valid = pos < edges.shape[0]
    index = xp.where(key_valid, pos, xp.zeros_like(pos))
    k = xp_take_rows(edges, xp.reshape(index, (-1,)))
    q = xp_take_rows(xp.reshape(rows, (-1, size)), query)

    key_center = xp.reshape(xp_take_rows(dst, k), (-1, size))
    query_center = xp_take_rows(centers, query)
    query_valid = xp_take_rows(xp.reshape(valid, (-1, size)), query)
    mask = (
        (key_center[:, :, None] == query_center[:, None, :])
        & key_valid[:, :, None]
        & query_valid[:, None, :]
    )
    segments = xp.broadcast_to(query[:, None], q.shape)
    return AttentionTiles(
        degree, rows, xp.reshape(q, (-1,)), k, mask, xp.reshape(segments, (-1,))
    )
