# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph reductions of occupied and vacant neighbor moments for SE descriptors."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import array_api_compat

from deepmd.dpmodel.descriptor.se.embedding import (
    se_embedding,
    se_graph_env,
)
from deepmd.dpmodel.neighbor.local.selection import (
    vacant_intervals,
)
from deepmd.tensors.array_api import (
    Array,
    xp_add_at,
    xp_has_static_size,
    xp_index_iota,
    xp_prefix_sum,
    xp_take_rows,
)
from deepmd.tensors.segments import (
    segment_sum,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.descriptor.se.embedding import (
        RadialEmbeddingSE,
        SeGraphEnv,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )


def _embed(
    descriptor: RadialEmbeddingSE,
    species: int,
    group: SeGraphEnv,
    atype: Array,
    lookup: Callable,
) -> tuple[Array, Array]:
    """Evaluate each vacant row once, in the same network call as the real edges."""
    xp = array_api_compat.array_namespace(group.env)
    slots = group.vacant[..., :1]
    radial = group.env[:, :1]
    ntypes, width, _ = slots.shape
    ng = descriptor.neuron[-1]
    if descriptor.type_one_side:
        size = ntypes * width
        inputs = xp.concat((xp.reshape(slots, (size, 1)), radial), axis=0)
        values = se_embedding(descriptor, (species,), inputs, lookup=lookup)
        # The explicit stop keeps the data-dependent edge count in the
        # slice bounds used by the graph compiler.
        real = values[size : values.shape[0], :]
        return xp.reshape(values[:size, :], (ntypes, width, ng)), real

    centers = xp_take_rows(atype, group.dst)
    real = xp.zeros(
        (centers.shape[0], ng),
        dtype=radial.dtype,
        device=radial.device,
    )
    vacant = []
    # Keep a fixed edge axis to avoid synchronizing on per-species counts.
    for ti in range(ntypes):
        selected = centers == ti
        inputs = xp.concat((slots[ti, :, :], radial), axis=0)
        values = se_embedding(descriptor, (ti, species), inputs, lookup=lookup)
        vacant.append(values[:width, :])
        occupied = values[width : values.shape[0], :]
        real = xp.where(selected[:, None], occupied, real)
    return xp.stack(vacant, axis=0), real


def moment_input(value: Array) -> Array:
    """Accumulate products and sums in at least single precision before normalization."""
    xp = array_api_compat.array_namespace(value)
    return xp.astype(value, xp.result_type(value.dtype, xp.float32), copy=False)


def _vacant_sum(vacant: Array, atype: Array, group: SeGraphEnv) -> Array:
    """Sum vacant suffixes or gaps between assigned species slots."""
    count = group.count
    xp = array_api_compat.array_namespace(vacant)
    ntypes, width = vacant.shape[:2]
    # A center with k real neighbors uses slots [k, width) of its type.
    # The initial zero accounts for a completely filled block.
    rows = xp.flip(vacant, axis=1)
    sums = xp_prefix_sum(rows, axis=1)
    shape = (ntypes * (width + 1), *vacant.shape[2:])
    sums = xp.reshape(sums, shape)
    if group.slot is None:
        return xp_take_rows(sums, atype * (width + 1) + (width - count))
    owner, lo, hi = vacant_intervals(count, group.slot, width)
    end = xp_take_rows(atype, owner) * (width + 1) + width
    gaps = xp_take_rows(sums, end - lo) - xp_take_rows(sums, end - hi)
    return segment_sum(gaps, owner, count.shape[0])


def project_edges(
    dst: Array,
    count: Array,
    env: Array,
    embedding: Array,
    missing: Array | None = None,
) -> Array:
    """Sum outer products over the neighbors of each center.

    For E edges in ``dst`` order, ``count`` gives the number of rows at each
    of N centers. The product of ``env`` with shape (E, D) and ``embedding``
    with shape (E, ng) reduces the edge axis within each block. An optional
    vacancy contribution initializes the result with shape (N, D, ng).
    """
    xp = array_api_compat.array_namespace(embedding)
    edges, ng = embedding.shape
    # Direct accumulation avoids padding and intermediate reductions for
    # small neighborhoods. Block contraction bounds the number of outer
    # products held at once when the edge axis is large or symbolic.
    terms = edges * env.shape[1] * ng
    if xp_has_static_size(embedding, terms) and terms <= 1 << 20:
        centers = dst
        product = env[:, :, None] * embedding[:, None, :]
    else:
        centers, product = _project_blocks(dst, count, env, embedding)
    if missing is None:
        return segment_sum(product, centers, count.shape[0])
    return xp_add_at(missing, centers, xp.astype(product, missing.dtype, copy=False))


def _project_blocks(
    dst: Array, count: Array, env: Array, embedding: Array
) -> tuple[Array, Array]:
    """Return center IDs and partial moments for blocks of adjacent edges."""
    xp = array_api_compat.array_namespace(embedding)
    edges, ng = embedding.shape
    block = 8
    # Edges are grouped by center. Each center requires at most block - 1
    # trailing zeros, so the allocation needs no device-side count readback.
    blocks = (edges + (block - 1) * count.shape[0]) // block
    # Each occupied block also needs an edge. Concrete lengths permit
    # this tighter bound for sparse species without guarding symbolic sizes.
    if xp_has_static_size(embedding, edges) and xp_has_static_size(count, blocks):
        blocks = min(blocks, edges)
    padding = (-count) % block
    offsets = xp.cumulative_sum(padding) - padding
    slot = xp_index_iota(dst) + xp_take_rows(offsets, dst)

    # Slot indices are unique. The first occupied row identifies the center
    # of each block, and unused blocks contribute a zero matrix to center zero.
    size = blocks * block
    centers = segment_sum(dst, slot, size)[:size:block]
    g = xp.reshape(segment_sum(embedding, slot, size), (blocks, block, ng))
    r = xp.reshape(segment_sum(env, slot, size), (blocks, block, env.shape[1]))
    return centers, xp.matmul(xp.matrix_transpose(r), g)


def _species_sum(
    descriptor: RadialEmbeddingSE,
    species: int,
    group: SeGraphEnv,
    atype: Array,
    radial_only: bool,
    lookup: Callable,
) -> Array:
    """Accumulate occupied rows into each center's vacant-slot contribution."""
    vacant, real = _embed(descriptor, species, group, atype, lookup)
    vacant, real = moment_input(vacant), moment_input(real)
    if radial_only:
        return xp_add_at(_vacant_sum(vacant, atype, group), group.dst, real)

    product = moment_input(group.vacant)[..., :, None] * vacant[..., None, :]
    missing = _vacant_sum(product, atype, group)
    return project_edges(group.dst, group.count, moment_input(group.env), real, missing)


def se_graph_sum(
    descriptor: RadialEmbeddingSE,
    graph: NeighborGraph,
    atype: Array,
    *,
    radial_only: bool,
    lookup: Callable,
) -> Array:
    """Accumulate G for SE-R or GᵀR for SE-A before normalizing by slot count."""
    groups = se_graph_env(descriptor, graph, atype, radial_only=radial_only)
    total = sum(
        _species_sum(descriptor, tt, group, atype, radial_only, lookup)
        for tt, group in enumerate(groups)
    )
    if radial_only:
        return total
    xp = array_api_compat.array_namespace(total)
    return xp.matrix_transpose(total)
