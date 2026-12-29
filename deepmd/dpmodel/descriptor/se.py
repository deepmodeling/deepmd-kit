# SPDX-License-Identifier: LGPL-3.0-or-later
"""Species-resolved environment rows and graph reductions for SE descriptors."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    xp_add_at,
    xp_index_iota,
    xp_take_rows,
)
from deepmd.dpmodel.neighbor.graph.env import (
    slot_env_mat,
)
from deepmd.dpmodel.neighbor.graph.segment import (
    segment_sum,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    type_slots,
)

from .tabulated import (
    sorted_multiplicity,
    sorted_sentinel,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )

    from .se_e2_a import (
        DescrptSeA,
    )
    from .se_r import (
        DescrptSeR,
    )
    from .se_t import (
        DescrptSeT,
    )


class SeGraphEnv(NamedTuple):
    """Environment rows of one species block with capacity W.

    The E selected edges have center indices ``dst``, in-block positions
    ``slot`` and normalized rows ``env`` with shape (E, D). Each of the
    N centers uses the suffix of ``vacant`` starting at ``count``, its
    number of occupied slots. The table has shape (ntypes, W, D) and
    is indexed by center type and slot.
    The optional boolean ``keep`` identifies edges eligible for angles.
    """

    dst: Array
    slot: Array
    count: Array
    env: Array
    vacant: Array
    keep: Array | None


def se_graph_env(
    descriptor: DescrptSeA | DescrptSeR | DescrptSeT,
    graph: NeighborGraph,
    atype: Array,
    *,
    radial_only: bool = False,
) -> Iterator[SeGraphEnv]:
    """Yield occupied and vacant rows in neighbor species order.

    The mixed cap and model pair exclusions precede species selection.
    Only occupied slots read displacements. A vacant slot has zero raw
    geometry, whereas a descriptor exclusion zeros the normalized row.
    """
    xp = array_api_compat.array_namespace(graph.edge_vec)

    # Evaluate the geometry once across species. Absolute slot numbers
    # index the statistics, while edge counts delimit the network inputs.
    groups = tuple(type_slots(graph, atype, descriptor.sel))
    edges = xp.concat([group.edges for group in groups], axis=0)
    slot = xp.concat(
        [group.slot + descriptor.sel_cumsum[tt] for tt, group in enumerate(groups)],
        axis=0,
    )
    rows = slot_env_mat(
        graph,
        atype,
        edges,
        slot,
        descriptor.davg,
        descriptor.dstd,
        descriptor.rcut,
        descriptor.rcut_smth,
        descriptor.env_protection,
        precision=descriptor.precision,
        radial_only=radial_only,
    )
    env = rows.env
    vacant = rows.vacant()
    keep = None
    if descriptor.emask.get_exclude_types():
        edge_keep = descriptor.emask.build_edge_exclude_mask(graph.edge_index, atype)
        keep = xp.astype(xp_take_rows(edge_keep, edges), xp.bool)
        env = env * xp.astype(keep[:, None], env.dtype)

    start = 0
    for tt, group in enumerate(groups):
        left, right = descriptor.sel_cumsum[tt : tt + 2]
        end = start + group.edges.shape[0]
        yield SeGraphEnv(
            rows.dst[start:end],
            group.slot,
            group.count,
            env[start:end, :],
            vacant[:, left:right, :],
            None if keep is None else keep[start:end],
        )
        start = end


def se_embedding(
    descriptor: DescrptSeA | DescrptSeR | DescrptSeT,
    key: tuple[int, ...],
    inputs: Array,
    *,
    angular: bool = False,
) -> Array:
    """Evaluate scalar inputs in the species network or its tabulated form."""
    if not descriptor.compress:
        return descriptor.embeddings[key].call(inputs)

    # Tables follow NetworkCollection order, with the first species varying
    # fastest. A fully excluded network can have an empty table in a record.
    index = descriptor.embeddings._convert_key(key)
    table = descriptor.compress_data[index]
    if array_api_compat.size(table) == 0:
        xp = array_api_compat.array_namespace(inputs)
        return xp.zeros(
            (inputs.shape[0], descriptor.neuron[-1]),
            dtype=inputs.dtype,
            device=array_api_compat.device(inputs),
        )
    return descriptor._tabulate_points(
        descriptor.compress_data,
        descriptor.compress_info,
        inputs,
        index=index,
        angular=angular,
    )


def _embed(
    descriptor: DescrptSeA | DescrptSeR,
    species: int,
    group: SeGraphEnv,
    atype: Array,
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
        values = se_embedding(descriptor, (species,), inputs)
        return xp.reshape(values[:size, :], (ntypes, width, ng)), values[size:, :]

    # A fixed edge axis keeps center selection independent of device-side
    # counts. Each vacant block needs only its own center network.
    centers = xp_take_rows(atype, group.dst)
    real = xp.zeros(
        (centers.shape[0], ng),
        dtype=radial.dtype,
        device=array_api_compat.device(radial),
    )
    vacant = []
    for ti in range(ntypes):
        inputs = xp.concat((slots[ti, :, :], radial), axis=0)
        values = se_embedding(descriptor, (ti, species), inputs)
        vacant.append(values[:width, :])
        real = xp.where((centers == ti)[:, None], values[width:, :], real)
    return xp.stack(vacant, axis=0), real


def _vacant_sum(
    vacant: Array, atype: Array, count: Array, *, sentinel: Array | None = None
) -> Array:
    """Sum the suffix of unoccupied slots for each center."""
    xp = array_api_compat.array_namespace(vacant)
    ntypes, width = vacant.shape[:2]
    # A center with k real neighbors uses slots [k, width) of its type.
    # The initial zero accounts for a completely filled block.
    rows = xp.flip(vacant, axis=1)
    sums = xp.cumulative_sum(rows, axis=1, include_initial=True)
    shape = (ntypes * (width + 1), *vacant.shape[2:])
    sums = xp.reshape(sums, shape)
    if sentinel is not None:
        # The first sentinel in a suffix replaces all rows from that slot
        # to the end. In reverse slot order it starts a run of suffixes
        # with the same correction. The empty suffix starts a run with
        # no correction. All runs are shared by centers of that type.
        starts = xp.concat(
            (xp.ones_like(sentinel[:, :1]), xp.flip(sentinel, axis=1)), axis=1
        )
        run = xp.cumulative_sum(xp.astype(xp.reshape(starts, (-1,)), xp.int64))
        first = xp.searchsorted(run, run)
        length = xp.arange(
            1, width + 1, dtype=vacant.dtype, device=array_api_compat.device(vacant)
        )
        repeated = xp.concat(
            (xp.zeros_like(rows[:, :1, ...]), rows * length[None, :, None, None]),
            axis=1,
        )
        sums = (
            sums
            - xp_take_rows(sums, first)
            + xp_take_rows(xp.reshape(repeated, shape), first)
        )
    return xp_take_rows(sums, atype * (width + 1) + (width - count))


def project_edges(
    dst: Array,
    count: Array,
    env: Array,
    embedding: Array,
    missing: Array | None = None,
) -> Array:
    """Contract center-grouped rows in blocks of eight.

    For E edges in ``dst`` order, ``count`` gives the number of rows at each
    of N centers. The product of ``env`` with shape (E, D) and ``embedding``
    with shape (E, ng) reduces the edge axis within each block. An optional
    vacancy contribution initializes the result with shape (N, D, ng).
    """
    xp = array_api_compat.array_namespace(embedding)
    edges, ng = embedding.shape
    block = 8
    # Edges are grouped by center. Each center requires at most block - 1
    # trailing zeros, so the allocation needs no device-side count readback.
    blocks = (edges + (block - 1) * count.shape[0]) // block
    # Each occupied block also needs an edge. Concrete lengths permit
    # this tighter bound for sparse species without guarding symbolic sizes.
    if isinstance(edges, int) and isinstance(blocks, int):
        blocks = min(blocks, edges)
    padding = (-count) % block
    offsets = xp.cumulative_sum(padding) - padding
    slot = xp_index_iota(dst) + xp_take_rows(offsets, dst)

    # Slot indices are unique. The first occupied row identifies the center
    # of each block, and unused blocks contribute a zero matrix to center zero.
    size = blocks * block
    centers = segment_sum(dst, slot, size)[::block]
    g = xp.reshape(segment_sum(embedding, slot, size), (blocks, block, ng))
    r = xp.reshape(segment_sum(env, slot, size), (blocks, block, env.shape[1]))
    # A direct reduction avoids the launch overhead of short batched matrix
    # products. Limit its temporary to 4 MiB in single precision. Matrix
    # multiplication keeps the working set bounded for wider or symbolic axes.
    terms = size * env.shape[1] * ng
    if isinstance(terms, int) and terms <= 1 << 20:
        product = xp.sum(r[:, :, :, None] * g[:, :, None, :], axis=1)
    else:
        product = xp.matmul(xp.matrix_transpose(r), g)
    if missing is None:
        return segment_sum(product, centers, count.shape[0])
    return xp_add_at(missing, centers, xp.astype(product, missing.dtype, copy=False))


def _species_sum(
    descriptor: DescrptSeA | DescrptSeR,
    species: int,
    group: SeGraphEnv,
    atype: Array,
    radial_only: bool,
) -> Array:
    """Accumulate occupied rows into each center's vacant-slot contribution."""
    vacant, real = _embed(descriptor, species, group, atype)
    width = descriptor.sel[species]
    if radial_only:
        missing = _vacant_sum(vacant, atype, group.count)
        # SE-R averages each species block before weighting its share of
        # the total capacity. Both denominators include unoccupied slots.
        total = xp_add_at(missing, group.dst, real)
        mean = total / width if width else total
        return mean * (width / descriptor.nnei)

    xp = array_api_compat.array_namespace(vacant)
    vacant = group.vacant[..., :, None] * vacant[..., None, :]
    count = group.count
    sentinel = None
    if descriptor.compress and descriptor._fold_sorted_tail and width:
        last = group.vacant[:, -1, 0]
        weight, tail = sorted_multiplicity(
            group.dst,
            group.slot,
            group.env,
            xp.ones_like(group.slot),
            count,
            width,
            vacant_last=xp_take_rows(last, atype),
        )
        real = real * xp.astype(weight[:, None], real.dtype)
        # A folded occupied row already includes every vacant slot.
        count = xp.where(tail > 0, xp.full_like(count, width), count)
        sentinel = sorted_sentinel(group.vacant, last[:, None])
    missing = _vacant_sum(vacant, atype, count, sentinel=sentinel)
    return project_edges(group.dst, group.count, group.env, real, missing)


def se_graph_sum(
    descriptor: DescrptSeA | DescrptSeR,
    graph: NeighborGraph,
    atype: Array,
    *,
    radial_only: bool,
) -> Array:
    """Accumulate the mean of G for SE-R or the sum of GᵀR for SE-A."""
    groups = se_graph_env(descriptor, graph, atype, radial_only=radial_only)
    total = sum(
        _species_sum(descriptor, tt, group, atype, radial_only)
        for tt, group in enumerate(groups)
    )
    if radial_only:
        return total
    xp = array_api_compat.array_namespace(total)
    return xp.matrix_transpose(total)
