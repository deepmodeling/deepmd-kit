# SPDX-License-Identifier: LGPL-3.0-or-later
"""Block products for self-attention over ragged neighborhoods."""

from __future__ import (
    annotations,
)

from typing import (
    NamedTuple,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_add_at,
    xp_hint_dynamic_size,
    xp_index_iota,
    xp_take_first_n,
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
_MAX_BLOCK_ELEMENTS = 4_000_000
_DISPROPORTIONATE_PAD_FLOOR = 65_536
_DISPROPORTIONATE_PAD_RATIO = 8


def is_symbolic_tracing(x: Array) -> bool:
    """Return whether execution is currently inside a symbolic/JIT trace."""
    if array_api_compat.is_torch_array(x):
        import torch
        from torch.fx.experimental.proxy_tensor import (
            get_proxy_mode,
        )

        return torch.compiler.is_compiling() or get_proxy_mode() is not None
    if array_api_compat.is_jax_array(x):
        import jax

        return isinstance(x, jax.core.Tracer)
    xp = array_api_compat.array_namespace(x)
    if getattr(xp, "__name__", "") == "deepmd._vendors.ndtensorflow":
        import tensorflow as tf

        return not tf.executing_eagerly()
    return False


class BlockDenseGraph(NamedTuple):
    """Per-center block-dense view of active edges ``(N, D_max)``.

    When ``static_nnei`` is provided, the flat edge axis is already
    center-major ``(N, static_nnei)``, so gather and scatter are zero-copy
    reshapes. Otherwise, active edges are packed into ``(N, D_max)`` slots
    using ``e_idx`` (with ``e_tot`` as an out-of-band zero sentinel for
    padded slots).
    """

    e_idx: Array | None
    valid: Array
    degree: Array
    n_total: int
    e_tot: int
    static_nnei: int | None
    dmax: int | None

    def pad_edge(self, x: Array) -> Array:
        """Append a zero sentinel row to ``(E, *C)`` for packed block gathers."""
        if self.static_nnei is not None:
            return x
        xp = array_api_compat.array_namespace(x)
        dev = array_api_compat.device(x)
        zero_row = xp.zeros((1, *x.shape[1:]), dtype=x.dtype, device=dev)
        return xp.concat([x, zero_row], axis=0)

    def gather_padded(
        self, x_pad: Array, c0: int | None = None, c1: int | None = None
    ) -> Array:
        """Gather a full or center-sliced block from ``pad_edge(x)``."""
        xp = array_api_compat.array_namespace(x_pad)
        if self.static_nnei is not None:
            if c0 is None:
                return xp.reshape(
                    x_pad, (self.n_total, self.static_nnei, *x_pad.shape[1:])
                )
            assert c1 is not None
            x_slice = x_pad[c0 * self.static_nnei : c1 * self.static_nnei, ...]
            return xp.reshape(x_slice, (c1 - c0, self.static_nnei, *x_pad.shape[1:]))
        assert self.e_idx is not None
        if c0 is None:
            e_idx_c = self.e_idx
            rows = self.valid.shape[0]
        else:
            assert c1 is not None
            e_idx_c = self.e_idx[c0:c1, ...]
            rows = c1 - c0
        gathered = xp_take_rows(x_pad, xp.reshape(e_idx_c, (-1,)))
        return xp.reshape(gathered, (rows, *self.valid.shape[1:], *x_pad.shape[1:]))

    def gather(self, x: Array, c0: int | None = None, c1: int | None = None) -> Array:
        """Gather edge-axis array ``(E, *C)`` to ``(C_chunk, D_max, *C)``."""
        return self.gather_padded(self.pad_edge(x), c0, c1)

    def extract_chunk_scatter(
        self, vals_c: Array, c0: int, c1: int
    ) -> tuple[Array, Array | None]:
        """Extract active edge values (and indices) for center chunk ``[c0, c1)``."""
        xp = array_api_compat.array_namespace(vals_c)
        trailing = vals_c.shape[2:]
        if self.static_nnei is not None:
            return xp.reshape(vals_c, (-1, *trailing)), None
        assert self.e_idx is not None
        flat_valid = xp.reshape(self.valid[c0:c1, ...], (-1,))
        flat_vals = xp.reshape(vals_c, (-1, *trailing))[flat_valid]
        flat_idx = xp.reshape(self.e_idx[c0:c1, ...], (-1,))[flat_valid]
        return flat_vals, flat_idx

    def scatter_extracted(
        self,
        val_chunks: list[Array],
        idx_chunks: list[Array],
        like: Array,
        trailing: tuple[int, ...],
    ) -> Array:
        """Scatter active chunk outputs directly to ``(E, *C)`` without full padding."""
        xp = array_api_compat.array_namespace(like)
        dev = array_api_compat.device(like)
        if not val_chunks:
            return xp.zeros((self.e_tot, *trailing), dtype=like.dtype, device=dev)
        if self.static_nnei is not None:
            return xp.concat(val_chunks, axis=0)
        all_vals = xp.concat(val_chunks, axis=0)
        all_idx = xp.concat(idx_chunks, axis=0)
        out = xp.zeros((self.e_tot, *trailing), dtype=all_vals.dtype, device=dev)
        return xp_add_at(out, all_idx, all_vals)

    def scatter_sum(self, vals_b: Array) -> Array:
        """Scatter ``(N, D_max, *C)`` values back to ``(E, *C)``."""
        xp = array_api_compat.array_namespace(vals_b)
        if self.static_nnei is not None:
            return xp.reshape(vals_b, (self.e_tot, *vals_b.shape[2:]))
        assert self.e_idx is not None
        dev = array_api_compat.device(vals_b)
        trailing = vals_b.shape[2:]
        mask_shape = (*self.valid.shape, *((1,) * len(trailing)))
        masked = vals_b * xp.astype(xp.reshape(self.valid, mask_shape), vals_b.dtype)
        out_pad = xp.zeros((self.e_tot + 1, *trailing), dtype=vals_b.dtype, device=dev)
        out_pad = xp_add_at(
            out_pad,
            xp.reshape(self.e_idx, (-1,)),
            xp.reshape(masked, (-1, *trailing)),
        )
        return xp_take_first_n(out_pad, 0, self.e_tot)


def _build_block_dense_graph_impl(
    dst: Array,
    edge_mask: Array,
    n_total: int,
    *,
    presorted: bool = False,
    static_nnei: int | None = None,
    max_padded_ratio: int | None = None,
    max_padded_floor: int = _DISPROPORTIONATE_PAD_FLOOR,
) -> BlockDenseGraph | None:
    """Pack edges by center into a ``(N, D_max)`` block-dense index plan."""
    xp = array_api_compat.array_namespace(dst, edge_mask)
    dev = array_api_compat.device(dst)
    e_tot = dst.shape[0]
    if static_nnei is not None:
        valid = xp.reshape(edge_mask, (n_total, static_nnei))
        degree = segment_sum(xp.astype(edge_mask, xp.int64), dst, n_total)
        return BlockDenseGraph(
            None,
            valid,
            degree,
            n_total,
            e_tot,
            static_nnei,
            static_nnei if isinstance(static_nnei, int) else None,
        )

    (edges,) = xp.nonzero(edge_mask)
    xp_hint_dynamic_size(edges)
    centers = xp_take_rows(dst, edges)
    if not presorted:
        if array_api_compat.is_torch_array(centers):
            centers, order = centers.sort(stable=True)
        else:
            order = xp.argsort(centers, stable=True)
            centers = xp_take_rows(centers, order)
        edges = xp_take_rows(edges, order)

    degree = segment_sum(xp.ones_like(centers, dtype=xp.int64), centers, n_total)
    end = xp.cumulative_sum(degree)
    start = end - degree
    one = xp.ones((1,), dtype=xp.int64, device=dev)
    dmax_t = xp.max(xp.concat([degree, one]))
    tracing = is_symbolic_tracing(dst)
    dmax_int: int | None = None
    if not tracing:
        dmax_int = (
            int(dmax_t.item())
            if array_api_compat.is_torch_array(dmax_t)
            else int(dmax_t)
        )
        if (
            max_padded_ratio is not None
            and isinstance(n_total, int)
            and n_total * dmax_int > max_padded_floor
            and n_total * dmax_int > max_padded_ratio * max(edges.shape[0], 1)
        ):
            return None
        slots = xp.arange(dmax_int, dtype=xp.int64, device=dev)
    elif array_api_compat.is_torch_array(dmax_t):
        import torch

        dmax_sym = dmax_t.item()
        torch._check(dmax_sym >= 1)
        slots = torch.arange(dmax_sym, dtype=torch.int64, device=dev)
    else:
        slots = xp.arange(dmax_t, dtype=xp.int64, device=dev)

    valid = slots[None, :] < degree[:, None]
    pos = start[:, None] + slots[None, :]
    safe_pos = xp.where(valid, pos, xp.zeros_like(pos))
    edges_pad = xp.concat(
        [edges, xp.full((1,), e_tot, dtype=edges.dtype, device=dev)], axis=0
    )
    e_idx = xp_take_rows(edges_pad, xp.reshape(safe_pos, (-1,)))
    e_idx = xp.reshape(e_idx, valid.shape)
    e_idx = xp.where(valid, e_idx, xp.full_like(e_idx, e_tot))
    return BlockDenseGraph(
        e_idx,
        valid,
        degree,
        n_total,
        e_tot,
        None,
        dmax_int,
    )


def build_block_dense_graph(
    dst: Array,
    edge_mask: Array,
    n_total: int,
    *,
    presorted: bool = False,
    static_nnei: int | None = None,
) -> BlockDenseGraph:
    """Pack edges by center into a ``(N, D_max)`` block-dense index plan."""
    block = _build_block_dense_graph_impl(
        dst,
        edge_mask,
        n_total,
        presorted=presorted,
        static_nnei=static_nnei,
        max_padded_ratio=None,
    )
    assert block is not None
    return block


def try_build_block_dense_graph(
    dst: Array,
    edge_mask: Array,
    n_total: int,
    *,
    presorted: bool = False,
    static_nnei: int | None = None,
    max_padded_ratio: int = _DISPROPORTIONATE_PAD_RATIO,
    max_padded_floor: int = _DISPROPORTIONATE_PAD_FLOOR,
) -> BlockDenseGraph | None:
    """Pack edges into ``(N, D_max)`` unless padding is disproportionate to ``E``."""
    return _build_block_dense_graph_impl(
        dst,
        edge_mask,
        n_total,
        presorted=presorted,
        static_nnei=static_nnei,
        max_padded_ratio=max_padded_ratio,
        max_padded_floor=max_padded_floor,
    )


def block_center_chunk_size(
    n_total: int,
    dmax: int | None,
    n_heads: int,
    x: Array,
    max_elements: int | None = None,
    channels: int = 0,
) -> int:
    """Return center chunk size for eager execution, or ``n_total`` when tracing."""
    if max_elements is None:
        max_elements = _MAX_BLOCK_ELEMENTS
    if dmax is None or not isinstance(n_total, int) or is_symbolic_tracing(x):
        return n_total
    per_center = max(1, dmax * (dmax * max(1, n_heads) + max(0, channels)))
    chunk = max(1, max_elements // per_center)
    return min(n_total, chunk) if n_total > 0 else 0


def block_dense_softmax(
    logits: Array,
    valid: Array,
    *,
    smooth: bool,
    shift: float,
    sw_b: Array | None = None,
    theta_b: Array | None = None,
    free_b: Array | None = None,
    degree: Array | None = None,
    sel: int = 0,
    vacant_count: Array | None = None,
    allow_masked_keys_in_smooth: bool = False,
) -> Array:
    """Compute masked or smooth slot-occupancy softmax over ``(C, H, Q, K)`` blocks."""
    xp = array_api_compat.array_namespace(logits, valid)
    if logits.shape[-1] == 0:
        out_dtype = logits.dtype
        if smooth:
            assert sw_b is not None
            out_dtype = xp.result_type(logits.dtype, sw_b.dtype)
        return xp.zeros(
            logits.shape, dtype=out_dtype, device=array_api_compat.device(logits)
        )
    key_valid = valid[:, None, None, :]
    query_valid = valid[:, None, :, None]
    if not smooth:
        masked_logits = xp.where(key_valid, logits, xp.full_like(logits, -xp.inf))
        row_max = xp.max(masked_logits, axis=-1, keepdims=True)
        row_max = xp.where(xp.isinf(row_max), xp.zeros_like(row_max), row_max)
        ex = xp.exp(masked_logits - row_max) * xp.astype(key_valid, logits.dtype)
        denom = xp.sum(ex, axis=-1, keepdims=True)
        safe = xp.where(denom > 0.0, denom, xp.ones_like(denom))
        return (ex / safe) * xp.astype(query_valid, ex.dtype)

    assert sw_b is not None
    sw_q = sw_b[:, None, :, None]
    sw_k = sw_b[:, None, None, :]
    shifted_logits = (logits + shift) * sw_q * sw_k - shift

    if allow_masked_keys_in_smooth:
        row_max = xp.max(shifted_logits, axis=-1, keepdims=True)
        ex = xp.exp(shifted_logits - row_max)
        denom = xp.sum(ex, axis=-1, keepdims=True)
        safe = xp.where(denom > 0.0, denom, xp.ones_like(denom))
        return (ex / safe) * sw_q * sw_k

    data_for_max = xp.where(
        key_valid, shifted_logits, xp.full_like(shifted_logits, -xp.inf)
    )
    row_max = xp.max(data_for_max, axis=-1, keepdims=True)

    if vacant_count is not None:
        vc = xp.astype(vacant_count, logits.dtype)[:, None, None, None]
        row_max = xp.where(
            vc > 0.0, xp.maximum(row_max, xp.full_like(row_max, -shift)), row_max
        )
        row_max = xp.where(xp.isinf(row_max), xp.zeros_like(row_max), row_max)
        ex = xp.exp(data_for_max - row_max) * xp.astype(key_valid, logits.dtype)
        ph_shift = xp.where(
            vc > 0.0, xp.full_like(row_max, -shift) - row_max, xp.zeros_like(row_max)
        )
        denom = xp.sum(ex, axis=-1, keepdims=True) + vc * xp.exp(ph_shift)
        safe = xp.where(denom > 0.0, denom, xp.ones_like(denom))
        return (ex / safe) * xp.astype(query_valid, ex.dtype) * sw_q * sw_k

    if theta_b is not None:
        assert free_b is not None and degree is not None
        phantom_count = xp.astype(sel - degree, logits.dtype)[:, None, None, None]
        row_max = xp.where(
            phantom_count > 0.0,
            xp.maximum(row_max, xp.full_like(row_max, -shift)),
            row_max,
        )
        row_max = xp.where(xp.isinf(row_max), xp.zeros_like(row_max), row_max)
        shifted = data_for_max - row_max
        ex = xp.exp(shifted) * xp.astype(key_valid, logits.dtype)
        ph_arg = xp.minimum(
            xp.full_like(row_max, -shift) - row_max, xp.full_like(row_max, 80.0)
        )
        ph_e = xp.exp(ph_arg)
        one_t = xp.ones_like(ex)
        log_ratio = xp.maximum(shifted - ph_arg, xp.full_like(ex, -1.0e4))
        theta_k = xp.astype(theta_b, ex.dtype)[:, None, None, :]
        below = log_ratio < 0.0
        tail_on = xp.logical_and(below, theta_k > 0.0)
        lr_t = xp.where(tail_on, log_ratio, xp.zeros_like(ex))
        th_t = xp.where(tail_on, theta_k * one_t, one_t)
        chi = xp.where(tail_on, xp.exp(lr_t / th_t), one_t)
        dead = xp.logical_and(below, xp.logical_not(tail_on))
        chi = xp.where(dead, xp.zeros_like(chi), chi)
        theta_dead = xp.where(dead, xp.zeros_like(theta_k * one_t), theta_k * one_t)
        bracket = (
            theta_dead * ex + (1.0 - theta_dead) * (ex - ph_e) * chi
        ) * xp.astype(key_valid, ex.dtype)
        free_e = xp.astype(free_b, ex.dtype)[:, None, None, None]
        denom = xp.sum(bracket, axis=-1, keepdims=True) + free_e * ph_e
        safe = xp.where(denom > 0.0, denom, xp.ones_like(denom))
        return (ex / safe) * xp.astype(query_valid, ex.dtype) * sw_q * sw_k

    row_max = xp.where(xp.isinf(row_max), xp.zeros_like(row_max), row_max)
    ex = xp.exp(data_for_max - row_max) * xp.astype(key_valid, logits.dtype)
    denom = xp.sum(ex, axis=-1, keepdims=True)
    safe = xp.where(denom > 0.0, denom, xp.ones_like(denom))
    return (ex / safe) * xp.astype(query_valid, ex.dtype) * sw_q * sw_k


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
    n_edges = edges.shape[0]
    last_idx = n_edges - 1 + (1 // (n_edges + 1))
    index = xp.where(valid, pos, xp.full_like(pos, last_idx))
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
