# SPDX-License-Identifier: LGPL-3.0-or-later
"""Distance selection and slots over compact, center-ordered edge rows."""

from __future__ import (
    annotations,
)

from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    xp_index_iota,
    xp_take_along_axis,
    xp_take_rows,
)
from deepmd.dpmodel.common import (
    get_xp_precision,
)

from .csr import (
    masked_endpoint_csr,
)
from .graph import (
    frame_id_from_n_node,
)
from .pairs import (
    expand_ranges,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

    from deepmd.dpmodel.array_api import (
        Array,
    )

    from .graph import (
        NeighborGraph,
    )


class TypeSlots(NamedTuple):
    """Occupied edge IDs, zero-based slot positions and counts per center."""

    edges: Array
    slot: Array
    count: Array


def nearest_neighbors(dst: Array, distance: Array, n_nodes: int, limit: int) -> Array:
    """Return center-grouped edge IDs in order of increasing distance.

    Ties retain candidate order, including distinct images of the same atom.
    Pair exclusions apply to this selection without replacing excluded edges.
    """
    xp = array_api_compat.array_namespace(distance)
    by_distance = xp.argsort(distance, stable=True)
    centers = xp_take_rows(dst, by_distance)
    order, rows = masked_endpoint_csr(centers, None, n_nodes)
    rank = xp_index_iota(order) - xp_take_rows(rows, xp_take_rows(centers, order))
    selected = xp.nonzero(rank < limit)[0]
    return xp_take_rows(by_distance, xp_take_rows(order, selected))


def rank_candidate_rows(
    distance: Array,
    counts: Array,
    limit: int,
    rcut: float,
    *,
    width: int | None = None,
) -> tuple[Array, Array]:
    """Rank candidates using the native NumPy or PyTorch row sort.

    Ties in an unstable sort depend on the candidate width, including empty
    columns. Each block pads only scalar keys and retains this width.

    Parameters
    ----------
    distance
        Distances in center order with shape (E,). Invalid candidates have
        infinite distance and retain their columns.
    counts
        Candidate counts per center with shape (N,).
    limit
        Maximum number of selected neighbors per center.
    rcut
        Inclusive distance cutoff.
    width
        Original candidate width. Defaults to the largest count. Supplying
        the width avoids reading the maximum back from the device.

    Returns
    -------
    edges, slots
        Indices into the candidate stream and zero-based ranks in each row.
    """
    xp = array_api_compat.array_namespace(distance)
    device = array_api_compat.device(distance)
    if not distance.shape[0] or not limit:
        empty = xp.empty((0,), dtype=xp.int64, device=device)
        return empty, empty
    if width is None:
        width = int(xp.max(counts))
    starts = xp.cumulative_sum(counts) - counts
    columns = xp.arange(width, dtype=xp.int64, device=device)
    # A final empty row permits gathering a full window at every row start.
    keys = xp.concat((distance, xp.full_like(columns, xp.inf, dtype=distance.dtype)))
    # Unfold exposes overlapping windows as a view. Gathering their starts
    # avoids materializing a full index matrix on the device.
    windows = (
        keys.unfold(0, width, 1) if array_api_compat.is_torch_array(keys) else None
    )
    # Limit each sort to 2 MiB of FP64 keys or a single row.
    rows_per_tile = max(1, (1 << 18) // width)
    edges, slots = [], []
    for begin in range(0, counts.shape[0], rows_per_tile):
        rows = slice(begin, begin + rows_per_tile)
        if windows is None:
            block = keys[starts[rows, None] + columns]
        else:
            block = xp_take_rows(windows, starts[rows])
        block[columns >= counts[rows, None]] = xp.inf
        order = xp.argsort(block, axis=-1, stable=False)[:, :limit]
        row, rank = xp.nonzero(xp_take_along_axis(block, order, 1) <= rcut)
        edges.append(starts[rows][row] + order[row, rank])
        slots.append(rank)
    return xp.concat(edges), xp.concat(slots)


def _center_order(
    graph: NeighborGraph, field: Array | None
) -> tuple[Array, Array, Array | None, Array | None]:
    """Return center-ordered destinations, validity, field and payload indices.

    The masked CSR omits excluded positions. Stable grouping of the complete
    payload retains their ranks, even when a producer permutes center blocks.
    """
    xp = array_api_compat.array_namespace(graph.edge_index)
    dst = graph.edge_index[1, :]
    if graph.destination_sorted:
        return dst, graph.edge_mask, field, None
    order = xp.argsort(dst, stable=True)
    return (
        xp_take_rows(dst, order),
        xp_take_rows(graph.edge_mask, order),
        xp_take_rows(field, order) if field is not None else None,
        order,
    )


def _row_ptr(dst: Array, n_nodes: int) -> Array:
    """Locate row boundaries in an ascending stream of center indices."""
    xp = array_api_compat.array_namespace(dst)
    nodes = xp.arange(n_nodes + 1, dtype=dst.dtype, device=array_api_compat.device(dst))
    return xp.searchsorted(dst, nodes)


def _masked_positions(mask: Array, rows: Array) -> tuple[Array, Array]:
    """Count surviving edges before each edge and each row boundary."""
    xp = array_api_compat.array_namespace(mask)
    prefix = xp.cumulative_sum(xp.astype(mask, xp.int64), include_initial=True)
    return prefix[:-1], xp_take_rows(prefix, rows)


def mixed_slots(
    graph: NeighborGraph,
    n_nodes: int,
    *,
    preserve_holes: bool = False,
    keep: Array | None = None,
) -> TypeSlots:
    """Number edges within the distance-ordered rows of the mixed selection.

    Model exclusions retain their positions when ``preserve_holes`` is true.
    A descriptor mask ``keep`` always filters edges after slot assignment.
    """
    xp = array_api_compat.array_namespace(graph.edge_index)
    dst, valid, keep, order = _center_order(graph, keep)
    occupied = valid if keep is None else valid & xp.astype(keep, xp.bool, copy=False)
    edges = xp.nonzero(occupied)[0]
    centers = xp_take_rows(dst, edges)
    rows = _row_ptr(centers, n_nodes)

    if preserve_holes or (
        graph.selection is not None and graph.selection.preserve_holes
    ):
        position, starts = edges, _row_ptr(dst, n_nodes)
    elif keep is not None:
        prefix, starts = _masked_positions(valid, _row_ptr(dst, n_nodes))
        position = xp_take_rows(prefix, edges)
    else:
        position, starts = xp_index_iota(edges), rows
    slot = position - xp_take_rows(starts, centers)
    if order is not None:
        edges = xp_take_rows(order, edges)
    return TypeSlots(edges, slot, rows[1:] - rows[:-1])


def needs_ranked_view(child: Any) -> bool:
    """Whether a child of a selected model consumes local neighbor rows."""
    return not child.requires_complete_frames() or child.uses_neighbor_slots


def ordered_edge_view(graph: NeighborGraph, ids: Array) -> NeighborGraph:
    """Gather center-ordered ranks, including holes, on the existing node axis."""
    selection = graph.selection
    if selection is None:
        raise ValueError("An ordered view requires a ranked parent graph.")
    xp = array_api_compat.array_namespace(ids)

    def take(value: Array | None) -> Array | None:
        return None if value is None else xp_take_rows(value, ids)

    return replace(
        graph,
        edge_index=xp.take(graph.edge_index, ids, axis=1),
        edge_vec=xp_take_rows(graph.edge_vec, ids),
        edge_mask=xp_take_rows(graph.edge_mask, ids),
        selection=replace(
            selection,
            displacements=take(selection.displacements),
            sources=take(selection.sources),
        ),
        destination_sorted=True,
        destination_row_ptr=None,
        destination_order=None,
        source_row_ptr=None,
        source_order=None,
        angle_index=None,
        angle_mask=None,
    )


def ranked_graph_view(
    graph: NeighborGraph,
    limit: int,
    *,
    precision: str | None,
    rcut: float | None = None,
    prefix: bool = True,
) -> NeighborGraph:
    """Restrict an ordered parent selection before a child's own exclusions.

    A mixed child sees the first ``limit`` positions. A species-wise child
    selects from the entire parent row. Masked positions count only for
    inputs whose caller has already assigned the final slots.
    """
    selection = graph.selection
    if selection is None:
        raise ValueError("A selected subgraph requires a ranked parent.")
    xp = array_api_compat.array_namespace(graph.edge_vec)
    dst, valid, _, order = _center_order(graph, None)
    if prefix:
        rows = _row_ptr(dst, selection.centers.shape[0])
        if selection.preserve_holes:
            position = xp_index_iota(dst)
        else:
            position, rows = _masked_positions(valid, rows)
        keep = position - xp_take_rows(rows, dst) < limit
        if not selection.preserve_holes:
            keep = keep & valid
        take = xp.nonzero(keep)[0]
        graph = ordered_edge_view(
            graph, take if order is None else xp_take_rows(order, take)
        )
    elif order is not None:
        graph = ordered_edge_view(graph, order)
    selection = graph.selection
    vector = graph.edge_vec
    physical = selection.displacements
    if rcut is not None:
        distance = xp.linalg.vector_norm(
            vector if physical is None else physical, axis=-1
        )
        graph = graph.mask_edges(distance <= rcut)
    sources = selection.sources
    if precision is not None:
        dtype = get_xp_precision(xp, precision)
        if vector.dtype != dtype:
            if sources is None:
                raise ValueError(
                    "Mixed endpoint precision requires the selected images."
                )
            centers = xp_take_rows(selection.centers, graph.edge_index[1, :])
            physical = vector
            vector = xp.astype(sources, dtype) - xp.astype(centers, dtype)
        sources = None
    return replace(
        graph,
        edge_vec=vector,
        selection=replace(
            selection,
            limit=limit,
            displacements=physical,
            preserve_holes=True,
            sources=sources,
        ),
    )


def type_slots(
    graph: NeighborGraph, atype: Array, sel: Sequence[int]
) -> Iterator[TypeSlots]:
    """Assign slots within the surviving distance-ordered rows of each center."""
    xp = array_api_compat.array_namespace(atype)
    src_type = xp_take_rows(atype, graph.edge_index[0, :])
    dst, valid, src_type, order = _center_order(graph, src_type)
    rows = _row_ptr(dst, atype.shape[0])
    for species, width in enumerate(sel):
        active = valid & (src_type == species)
        position, starts = _masked_positions(active, rows)
        slot = position - xp_take_rows(starts, dst)
        edges = xp.nonzero(active & (slot < width))[0]
        count = xp.clip(starts[1:] - starts[:-1], max=width)
        ids = xp_take_rows(order, edges) if order is not None else edges
        yield TypeSlots(ids, xp_take_rows(slot, edges), count)


def subslots(graph: NeighborGraph, slots: TypeSlots, keep: Array) -> TypeSlots:
    """Select a subset of occupied edges, preserving the original slot numbers."""
    xp = array_api_compat.array_namespace(keep)
    ids = xp.nonzero(keep)[0]
    edges = xp_take_rows(slots.edges, ids)
    dst = xp_take_rows(graph.edge_index[1, :], edges)
    rows = _row_ptr(dst, slots.count.shape[0])
    return TypeSlots(edges, xp_take_rows(slots.slot, ids), rows[1:] - rows[:-1])


def frame_first_index(n_node: Array, n_total: int) -> Array:
    """Identify the first node of each node's frame on a flat axis."""
    xp = array_api_compat.array_namespace(n_node)
    frame = frame_id_from_n_node(n_node, n_total=n_total)
    return xp_take_rows(xp.cumulative_sum(n_node) - n_node, frame)


def _vacant_intervals(
    dst: Array,
    count: Array,
    slot: Array | None,
    atype: Array,
    width: int,
) -> tuple[Array, Array, Array]:
    """Return each vacancy interval in the flattened type-by-slot table."""
    xp = array_api_compat.array_namespace(dst)
    centers = xp_index_iota(count)
    base = xp.astype(atype, xp.int64, copy=False) * width
    if slot is None:
        return centers, base + count, base + width

    # Model exclusions can leave holes in a mixed neighborhood. A boundary
    # after the final slot of each center separates adjacent centers' gaps.
    stride = width + 1
    end = xp.sort(xp.concat((dst * stride + slot, centers * stride + width)))
    # A fixed origin keeps the exclusive boundary axis the same length as
    # the sorted stream, including when the entire partition is empty.
    origin = xp.zeros((1,), dtype=end.dtype, device=array_api_compat.device(end))
    start = xp.concat((origin, end + 1))[:-1]
    centers = end // stride
    offset = xp_take_rows(base, centers) - centers * stride
    return centers, start + offset, end + offset


def vacant_rows(
    dst: Array,
    count: Array,
    slot: Array | None,
    atype: Array,
    empty: Array,
    *,
    include_zero: bool = False,
) -> tuple[Array, Array, Array, Array] | None:
    """Return owners, values, counts and first slots of equal vacant runs.

    A missing slot reads the corresponding row of the table with shape
    (ntypes, width, channels). Omit zero rows only when the output contracts
    with the row itself and its embedding cannot affect another message.
    """
    xp = array_api_compat.array_namespace(empty)
    active = (
        xp.ones_like(empty[:, :, 0], dtype=xp.bool)
        if include_zero
        else xp.any(empty != 0, axis=-1)
    )
    change = xp.any(empty[:, 1:, :] != empty[:, :-1, :], axis=-1)
    boundary = xp.ones_like(active[:, :1])
    starts = active & xp.concat((boundary, change), axis=1)
    (begin,) = xp.nonzero(xp.reshape(starts, (-1,)))
    if isinstance(begin.shape[0], int) and begin.shape[0] == 0:
        return None
    ends = active & xp.concat((change, boundary), axis=1)
    (last,) = xp.nonzero(xp.reshape(ends, (-1,)))
    stop = last + 1

    # Intersect intervals of vacant slots with runs of equal rows.
    center, lo, hi = _vacant_intervals(dst, count, slot, atype, empty.shape[1])
    first = xp.searchsorted(stop, lo, side="right")
    limit = xp.searchsorted(begin, hi, side="left")
    size = xp.where(hi > lo, limit - first, xp.zeros_like(first))
    gap, run = expand_ranges(limit, size)
    left = xp.maximum(xp_take_rows(begin, run), xp_take_rows(lo, gap))
    right = xp.minimum(xp_take_rows(stop, run), xp_take_rows(hi, gap))
    extra = xp_take_rows(xp.reshape(empty, (-1, empty.shape[-1])), left)
    owner = xp_take_rows(center, gap)
    return owner, extra, right - left, left % empty.shape[1]
