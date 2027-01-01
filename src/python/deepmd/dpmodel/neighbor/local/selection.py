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

from deepmd.atomistic.cell import (
    cell_indices,
)
from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.neighbor.local.graph import (
    ImageEdges,
    NeighborGraph,
    NeighborSelection,
    apply_pair_exclusion,
    edge_displacements,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.tensors.array_api import (
    xp_index_iota,
    xp_prefix_sum,
    xp_scatter_sum,
    xp_take_along_axis,
    xp_take_first_n,
    xp_take_rows,
)
from deepmd.tensors.segments import (
    expand_ranges,
    masked_endpoint_csr,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
        Sequence,
    )

    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


def nlist_distinguish_types(
    nlist: Array,
    atype: Array,
    sel: list[int],
) -> Array:
    """Take the first neighbors of each species in the supplied row order."""
    xp = array_api_compat.array_namespace(nlist, atype)
    nf, nloc, nnei = nlist.shape
    ret_nlist = []
    mask = nlist == -1
    tnlist_0 = xp.where(mask, xp.zeros_like(nlist), nlist)
    # Gather directly from (nf, nall) without materializing (nf, nloc, nall).
    tnlist = xp.reshape(
        xp_take_along_axis(atype, xp.reshape(tnlist_0, (nf, nloc * nnei)), axis=1),
        (nf, nloc, nnei),
    )
    tnlist = xp.where(mask, xp.full_like(tnlist, -1), tnlist)
    for species, limit in enumerate(sel):
        matches = tnlist == species
        order = xp.argsort(xp.astype(~matches, xp.int32), stable=True, axis=-1)
        order = order[..., : min(limit, nnei)]
        selected = xp_take_along_axis(nlist, order, axis=2)
        active = xp_take_along_axis(matches, order, axis=2)
        ret_nlist.append(_pad_rows(xp.where(active, selected, -1), limit))
    return xp.concat(ret_nlist, axis=-1)


def _pad_rows(rows: Array, limit: int) -> Array:
    """Append vacancies to a short row after all selection steps."""
    width = rows.shape[-1]
    if width >= limit:
        return rows
    xp = array_api_compat.array_namespace(rows)
    padding = xp.full(
        (*rows.shape[:-1], limit - width),
        -1,
        dtype=rows.dtype,
        device=rows.device,
    )
    return xp.concat((rows, padding), axis=-1)


def _image_positions(coord: Array) -> Array:
    """Preserve the image width even when the batch contains no frames."""
    if coord.ndim == 3:
        return coord
    xp = array_api_compat.array_namespace(coord)
    return xp.reshape(coord, (coord.shape[0], coord.shape[1] // 3, 3))


def candidate_order(
    primary: Array, owners: Array, shifts: Array | None = None
) -> Array:
    """Sort the last axis by the primary key, image shell, shift and owner.

    All axes of the keys match except for the trailing Cartesian axis of
    the integer image shifts. A primary key can be the distance itself or
    the group number of an already identified run of equal distances.
    Stable passes from least to most significant compare the full keys
    without modifying the distance or limiting the width of an atom ID.
    """
    xp = array_api_compat.array_namespace(primary)
    order = xp.argsort(owners, axis=-1, stable=True)
    if shifts is None:
        keys = (primary,)
    else:
        shifts = xp.astype(shifts, xp.int64, copy=False)
        x, y, z = shifts[..., 0], shifts[..., 1], shifts[..., 2]
        keys = (z, y, x, x * x + y * y + z * z, primary)
    for key in keys:
        values = xp_take_along_axis(key, order, axis=-1)
        rank = xp.argsort(values, axis=-1, stable=True)
        order = xp_take_along_axis(order, rank, axis=-1)
    return order


def format_nlist(
    extended_coord: Array,
    nlist: Array,
    nnei: int,
    rcut: float,
    extra_nlist_sort: bool = False,
    *,
    real_atoms: Array | None = None,
    owners: Array | None = None,
    box: Array | None = None,
) -> Array:
    """Filter image candidates by distance and fit them to the mixed quota.

    A candidate can be outside the cutoff even when the row fits, for
    example when a simulator includes a skin. Sorting is stable and applies
    if the row is oversized or ``extra_nlist_sort`` is true. Otherwise each
    surviving image keeps its original column, including interior holes.

    Parameters
    ----------
    extended_coord
        Local and image coordinates with shape (nf, nall, 3) or (nf, nall * 3).
    nlist
        Candidate image indices with shape (nf, nloc, width) and -1 for padding.
    nnei
        Number of slots per center.
    rcut
        Inclusive cutoff radius.
    extra_nlist_sort
        Whether to enforce distance order for every input width.
    real_atoms
        Valid sites with shape (nf, nall). A virtual center or image
        is absent before sorting and cannot consume the mixed quota.
    owners
        Stable source indices with shape (nf, nall). By default the image
        table itself is in canonical order.
    box
        Periodic cells with shape (nf, 3, 3) or (nf, 9). The source positions
        already include their lattice translations.

    Returns
    -------
    Array
        Selected indices with shape (nf, nloc, nnei) and -1 for missing slots.
    """
    xp = array_api_compat.array_namespace(extended_coord, nlist)
    nf, nloc, width = nlist.shape
    positions = _image_positions(extended_coord)
    centers = positions[:, :nloc, :]
    center = xp.arange(nloc, dtype=nlist.dtype, device=nlist.device)
    valid = (
        (nlist >= 0) & (nlist < positions.shape[1]) & (nlist != center[None, :, None])
    )
    index = xp.reshape(xp.where(valid, nlist, 0), (nf, nloc * width, 1))
    if real_atoms is not None:
        real_image = xp_take_along_axis(real_atoms, index[:, :, 0], axis=1)
        valid = valid & real_atoms[:, :nloc, None] & xp.reshape(real_image, nlist.shape)
    images = xp_take_along_axis(
        positions, xp.broadcast_to(index, (nf, nloc * width, 3)), axis=1
    )
    vectors = xp.reshape(images, (nf, nloc, width, 3)) - centers[:, :, None, :]
    distance = xp.linalg.vector_norm(vectors, axis=-1)
    valid = valid & (distance <= rcut)
    selected = xp.where(valid, nlist, -1)
    if extra_nlist_sort or width > nnei:
        keys = xp.where(valid, distance, xp.inf)
        source = nlist
        if owners is not None:
            source = xp.reshape(
                xp_take_along_axis(owners, index[..., 0], axis=1), nlist.shape
            )
        shifts = None
        if box is not None:
            # The cell index of a translated image is w_j + s. Subtract
            # the center's w_i without translating either endpoint again.
            cell = xp.astype(xp.reshape(box, (nf, 3, 3)), xp.float64, copy=False)
            cells = cell_indices(xp.astype(positions, xp.float64, copy=False), cell)
            cells = xp.astype(cells, xp.int64)
            image_cells = xp_take_along_axis(
                cells, xp.broadcast_to(index, images.shape), axis=1
            )
            shifts = xp.reshape(image_cells, (*nlist.shape, 3)) - cells[:, :nloc, None]
        order = candidate_order(keys, source, shifts)
        selected = xp_take_along_axis(selected, order[..., : min(nnei, width)], axis=-1)
    return _pad_rows(selected, nnei)


def build_multiple_neighbor_list(
    coord: Array,
    nlist: Array,
    requests: list[tuple[float, int]],
) -> dict[tuple[float, int], Array]:
    """Select independent prefixes of an ordered neighbor list.

    Parameters
    ----------
    coord
        Extended coordinates with shape (nf, nall, 3) or (nf, 3 * nall).
    nlist
        Distance-ordered image indices with shape (nf, nloc, width).
        Vacancies retain their positions.
    requests
        Pairs of inclusive cutoff in Å and maximum row width, in any order.

    Returns
    -------
    dict
        One list per distinct pair, padded with -1 to the requested width.
    """
    if not requests:
        return {}
    xp = array_api_compat.array_namespace(coord, nlist)
    nlist = _pad_rows(nlist, max(width for _, width in requests))
    nf, nloc, width = nlist.shape
    positions = _image_positions(coord)
    centers = xp_take_first_n(positions, 1, nloc)
    indices = xp.reshape(xp.where(nlist == -1, 0, nlist), (nf, nloc * width, 1))
    images = xp_take_along_axis(
        positions, xp.broadcast_to(indices, (nf, nloc * width, 3)), axis=1
    )
    vectors = xp.reshape(images, (nf, nloc, width, 3)) - centers[:, :, None, :]
    distance = xp.linalg.vector_norm(vectors, axis=-1)
    return {
        (rcut, limit): xp.where(distance[..., :limit] > rcut, -1, nlist[..., :limit])
        for rcut, limit in dict.fromkeys(requests)
    }


class TypeSlots(NamedTuple):
    """Occupied edge IDs, zero-based slot positions and counts per center."""

    edges: Array
    slot: Array
    count: Array


def neighbor_order(
    dst: Array,
    distance: Array,
    n_nodes: int,
    *,
    owners: Array | None = None,
    shifts: Array | None = None,
) -> tuple[Array, Array]:
    """Return candidate indices and their ranks in center-distance order.

    A dense image search already supplies candidates in canonical image
    and owner order. Unordered searches provide the same keys explicitly.
    """
    xp = array_api_compat.array_namespace(distance)
    by_distance = (
        xp.argsort(distance, stable=True)
        if owners is None
        else candidate_order(distance, owners, shifts)
    )
    centers = xp_take_rows(dst, by_distance)
    order, rows = masked_endpoint_csr(centers, None, n_nodes)
    rank = xp_index_iota(order) - xp_take_rows(rows, xp_take_rows(centers, order))
    return xp_take_rows(by_distance, order), rank


def nearest_neighbors(
    dst: Array,
    distance: Array,
    n_nodes: int,
    limit: int,
    *,
    owners: Array | None = None,
    shifts: Array | None = None,
) -> Array:
    """Select nearest images before pair exclusions, without replacement."""
    xp = array_api_compat.array_namespace(distance)
    order, rank = neighbor_order(dst, distance, n_nodes, owners=owners, shifts=shifts)
    return xp_take_rows(order, xp.nonzero(rank < limit)[0])


def _tie_break_order(
    edges: Array,
    group: Array,
    owners: Array,
    shifts: Array | None,
) -> Array:
    """Order tied edges within each group by lattice shell, shift and owner.

    The order matches dense image extension: non-decreasing squared integer
    shell ``sx^2 + sy^2 + sz^2``, lexicographic lattice shift ``(sx, sy, sz)``,
    and ascending owner index. Compact keys pack into a single non-negative
    64-bit integer when every field fits; wider inputs use chained stable sorts.
    """
    xp = array_api_compat.array_namespace(edges)
    if not edges.shape[0]:
        return xp.empty((0,), dtype=xp.int64, device=edges.device)
    owner = xp.astype(xp_take_rows(owners, edges), xp.int64, copy=False)
    if shifts is None:
        if bool(
            (group[-1] < (1 << 18)) & (xp.min(owner) >= 0) & (xp.max(owner) < (1 << 44))
        ):
            return xp.argsort((group << 44) | owner, stable=True)
        return candidate_order(group, owner)
    cell = xp.astype(xp_take_rows(shifts, edges), xp.int64, copy=False)
    shell = cell[:, 0] * cell[:, 0] + cell[:, 1] * cell[:, 1] + cell[:, 2] * cell[:, 2]
    if bool(
        (group[-1] < (1 << 18))
        & (xp.min(owner) >= 0)
        & (xp.max(owner) < (1 << 24))
        & xp.all((cell >= -7) & (cell <= 7))
    ):
        # Packed bits (62 used, non-negative int64):
        # [44..61] group < 2^18, [36..43] shell <= 147,
        # [32..35] sx+7, [28..31] sy+7, [24..27] sz+7, [0..23] owner < 2^24.
        key = (
            (group << 44)
            | (shell << 36)
            | ((cell[:, 0] + 7) << 32)
            | ((cell[:, 1] + 7) << 28)
            | ((cell[:, 2] + 7) << 24)
            | owner
        )
        return xp.argsort(key, stable=True)
    return candidate_order(group, owner, cell)


def rank_candidate_rows(
    distance: Array,
    counts: Array,
    limit: int,
    rcut: float,
    *,
    width: int | None = None,
    owners: Array,
    shifts: Array | None = None,
) -> tuple[Array, Array]:
    """Rank candidates per center and resolve distance ties before truncation.

    Resolve ties within a row by lattice shell ``sx^2 + sy^2 + sz^2``,
    lexicographic shift ``(sx, sy, sz)``, and ascending owner index. This
    order is independent of provider candidate order and row width, and
    resolves ties crossing ``limit`` before truncation.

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
    owners
        Local or flat owner indices with shape (E,) for canonical
        tie resolution. All neighbors of a center share the same frame offset,
        so flat and frame-local indices induce the same tie order.
    shifts
        Optional integer lattice shifts with shape (E, 3) for periodic tie
        resolution.

    Returns
    -------
    edges, slots
        Indices into the candidate stream and zero-based ranks in each row.
    """
    xp = array_api_compat.array_namespace(distance)
    device = distance.device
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
    kept = min(limit, width)
    false = xp.zeros((1,), dtype=xp.bool, device=device)
    for begin in range(0, counts.shape[0], rows_per_tile):
        rows = slice(begin, begin + rows_per_tile)
        if windows is None:
            block = keys[starts[rows, None] + columns]
        else:
            block = xp_take_rows(windows, starts[rows])
        block[columns >= counts[rows, None]] = xp.inf
        order = xp.argsort(block, axis=-1, stable=False)
        sorted_dist = xp_take_along_axis(block, order, 1)
        within = sorted_dist <= rcut
        # Include one candidate beyond the cap to detect a tie across it.
        stop = min(limit + 1, width)
        has_tie = stop > 1 and xp.any(
            (sorted_dist[:, 1:stop] == sorted_dist[:, : stop - 1]) & within[:, 1:stop]
        )
        if not has_tie:
            row, rank = xp.nonzero(within[:, :kept])
            edges.append(starts[rows][row] + order[row, rank])
            slots.append(rank)
            continue
        # Keep every active candidate up to the last retained distance so ties
        # crossing the limit boundary are resolved before truncation.
        mask = (
            within & (sorted_dist <= sorted_dist[:, limit - 1 : limit])
            if width > limit
            else within
        )
        row, rank = xp.nonzero(mask)
        tile_edges = starts[rows][row] + order[row, rank]
        lengths = sorted_dist[row, rank]
        equal = (rank[1:] != 0) & (lengths[1:] == lengths[:-1])
        # A new row or distance starts a tie group; extend the mask to include
        # the leading edge of every tied run.
        tied = xp.concat((false, equal))
        group = xp.cumulative_sum(xp.astype(~tied, xp.int64))
        tied = tied | xp.concat((equal, false))
        (tied_pos,) = xp.nonzero(tied)
        tied_edges = xp_take_rows(tile_edges, tied_pos)
        perm = _tie_break_order(
            tied_edges, xp_take_rows(group, tied_pos), owners, shifts
        )
        tile_edges[tied_pos] = xp_take_rows(tied_edges, perm)
        if width > limit:
            (keep,) = xp.nonzero(rank < limit)
            tile_edges = xp_take_rows(tile_edges, keep)
            rank = xp_take_rows(rank, keep)
        edges.append(tile_edges)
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
    nodes = xp.arange(n_nodes + 1, dtype=dst.dtype, device=dst.device)
    return xp.searchsorted(dst, nodes)


def _center_rows(graph: NeighborGraph, dst: Array, n_nodes: int) -> Array:
    """Locate complete ranked rows or the ordered physical prefix of a CSR."""
    if graph.destination_sorted and graph.destination_row_ptr is not None:
        return graph.destination_row_ptr
    return _row_ptr(dst, n_nodes)


def _masked_positions(mask: Array, rows: Array) -> tuple[Array, Array]:
    """Count surviving edges before each edge and each row boundary."""
    xp = array_api_compat.array_namespace(mask)
    prefix = xp_prefix_sum(xp.astype(mask, xp.int64))
    return prefix[:-1], xp_take_rows(prefix, rows)


def mixed_slot_ranks(
    graph: NeighborGraph, n_nodes: int, *, preserve_holes: bool = False
) -> Array:
    """Return mixed slot ranks in payload order without compacting masked edges.

    Only ranks at valid edges are meaningful. Keeping the input length avoids
    synchronizing the device for an occupied count during gradient selection.
    """
    xp = array_api_compat.array_namespace(graph.edge_index)
    dst, valid, _, order = _center_order(graph, None)
    rows = _center_rows(graph, dst, n_nodes)
    if preserve_holes or (
        graph.selection is not None and graph.selection.preserve_holes
    ):
        position = xp_index_iota(dst)
    else:
        position, rows = _masked_positions(valid, rows)
    rank = position - xp_take_rows(rows, dst)
    if order is None:
        return rank
    return xp_scatter_sum(xp.zeros_like(rank), 0, order, rank)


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
    rows = _center_rows(graph, dst, n_nodes)
    # Each boundary maps to the number of occupied edges preceding it.
    occupied_rows = xp.searchsorted(edges, rows)
    if preserve_holes or (
        graph.selection is not None and graph.selection.preserve_holes
    ):
        position, starts = edges, rows
    elif keep is not None:
        prefix, starts = _masked_positions(valid, rows)
        position = xp_take_rows(prefix, edges)
    else:
        position, starts = xp_index_iota(edges), occupied_rows
    # Gather each center's offset before compacting. The number of vacant
    # rows must be known before allocating the combined center array.
    offsets = xp_take_rows(starts, dst)
    slot = position - xp_take_rows(offsets, edges)
    if order is not None:
        edges = xp_take_rows(order, edges)
    return TypeSlots(edges, slot, occupied_rows[1:] - occupied_rows[:-1])


def needs_ranked_view(child: Any) -> bool:
    """Whether a child of a selected model consumes local neighbor rows."""
    return not child.requires_complete_frames() or child.uses_ranked_neighbors()


def supports_ranked_neighbors(children: Iterable[Any]) -> bool:
    """Require at least one local component and ranked support in every such component."""
    local = [child for child in children if needs_ranked_view(child)]
    return bool(local) and all(child.supports_ranked_neighbors() for child in local)


def ranked_edge_precision(children: Iterable[Any]) -> str | None:
    """Share one local edge precision or retain endpoints for mixed precisions."""
    precisions = {
        child.ranked_edge_precision() for child in children if needs_ranked_view(child)
    }
    return precisions.pop() if len(precisions) == 1 else None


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
            strain_vectors=take(selection.strain_vectors),
            sources=take(selection.sources),
        ),
        destination_sorted=True,
        destination_row_ptr=None,
        destination_order=None,
        source_row_ptr=None,
        source_order=None,
    )


def full_graph_views(
    graph: NeighborGraph, rcut: float, child_cutoffs: Iterable[float]
) -> dict[float, NeighborGraph]:
    """Share full-cutoff views across components on the same node axis.

    Shorter cutoffs mask edges before normalization and attention. Molecular
    components consume the entire frame independently of the local cutoff.
    """
    views = {rcut: graph}
    distance = None
    for radius in child_cutoffs:
        if radius in views:
            continue
        if graph.coord is not None:
            views[radius] = graph
            continue
        if distance is None:
            xp = array_api_compat.array_namespace(graph.edge_vec)
            distance = xp.linalg.vector_norm(graph.edge_vec, axis=-1)
        views[radius] = graph.mask_edges(distance <= radius)
    return views


def ranked_graph_view(
    graph: NeighborGraph,
    limit: int,
    *,
    precision: str | None,
    rcut: float | None = None,
    prefix: bool = True,
    views: dict | None = None,
) -> NeighborGraph:
    """Share selected physical edges across children of a ranked graph.

    The optional cache belongs to one parent graph evaluation. Precision
    changes the endpoint subtraction, leaving the selected rows, cutoff
    and physical displacements unchanged.
    """
    if views is None:
        views = {}
    key = (limit, prefix, rcut)
    if key not in views:
        views[key] = {None: _ranked_selection(graph, limit, prefix, rcut)}
    selected = views[key]
    if precision not in selected:
        selected[precision] = _ranked_endpoints(selected[None], precision)
    return selected[precision]


def _ranked_selection(
    graph: NeighborGraph, limit: int, prefix: bool, rcut: float | None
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
        rows = _center_rows(graph, dst, selection.centers.shape[0])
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
    if rcut is not None:
        physical = selection.displacements
        distance = xp.linalg.vector_norm(
            graph.edge_vec if physical is None else physical, axis=-1
        )
        graph = graph.mask_edges(distance <= rcut)
    return replace(
        graph,
        selection=replace(
            selection, limit=limit, preserve_holes=True, assigned_slots=None
        ),
    )


def _ranked_endpoints(graph: NeighborGraph, precision: str) -> NeighborGraph:
    """Subtract selected endpoint coordinates at one child's precision."""
    selection = graph.selection
    vector = graph.edge_vec
    xp = array_api_compat.array_namespace(vector)
    dtype = get_xp_precision(xp, precision)
    if vector.dtype == dtype:
        if selection.sources is None:
            return graph
        return replace(graph, selection=replace(selection, sources=None))
    if selection.sources is None:
        raise ValueError("Mixed endpoint precision requires the selected images.")
    centers = xp_take_rows(selection.centers, graph.edge_index[1, :])
    return replace(
        graph,
        edge_vec=xp.astype(selection.sources, dtype) - xp.astype(centers, dtype),
        selection=replace(selection, displacements=vector, sources=None),
    )


def _species_rows(
    graph: NeighborGraph,
    dst: Array,
    valid: Array,
    src_type: Array,
    n_nodes: int,
    sel: Sequence[int],
) -> Iterator[tuple[Array, Array, Array]]:
    """Yield selected masks, slot numbers and counts in center order."""
    xp = array_api_compat.array_namespace(dst)
    rows = _center_rows(graph, dst, n_nodes)
    assigned = (
        graph.selection is not None and graph.selection.assigned_slots is not None
    )
    if assigned:
        if tuple(sel) != graph.selection.assigned_slots:
            raise ValueError("The selected species blocks do not match the descriptor")
        column = xp_index_iota(dst) - xp_take_rows(rows, dst)
        start = 0
    for species, width in enumerate(sel):
        active = valid & (src_type == species)
        if assigned:
            slot = column - start
            start += width
            _, counts = _masked_positions(active, rows)
            yield active, slot, counts[1:] - counts[:-1]
            continue
        position, starts = _masked_positions(active, rows)
        slot = position - xp_take_rows(starts, dst)
        count = xp.clip(starts[1:] - starts[:-1], max=width)
        yield active & (slot < width), slot, count


def ordered_type_mask(graph: NeighborGraph, atype: Array, sel: Sequence[int]) -> Array:
    """Apply species quotas to center-ordered images without compacting each type."""
    xp = array_api_compat.array_namespace(atype)
    src_type = xp_take_rows(atype, graph.edge_index[0, :])
    selected = xp.zeros_like(graph.edge_mask)
    for active, _, _ in _species_rows(
        graph, graph.edge_index[1, :], graph.edge_mask, src_type, atype.shape[0], sel
    ):
        selected = selected | active
    return selected


def type_slots(
    graph: NeighborGraph, atype: Array, sel: Sequence[int]
) -> Iterator[TypeSlots]:
    """Read assigned columns or allocate each species from the mixed parent row."""
    xp = array_api_compat.array_namespace(atype)
    src_type = xp_take_rows(atype, graph.edge_index[0, :])
    dst, valid, src_type, order = _center_order(graph, src_type)
    for active, slot, count in _species_rows(
        graph, dst, valid, src_type, atype.shape[0], sel
    ):
        edges = xp.nonzero(active)[0]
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


def vacant_intervals(
    count: Array,
    slot: Array | None,
    width: int,
) -> tuple[Array, Array, Array]:
    """Return each vacancy interval as its owner and local slot bounds."""
    xp = array_api_compat.array_namespace(count)
    centers = xp_index_iota(count)
    if slot is None:
        return centers, count, xp.full_like(count, width)

    # Each occupied slot closes a gap. One additional boundary per center
    # closes the final gap, including the entire row of an isolated center.
    # Inserting these boundaries shifts the occupied indices by the number
    # of preceding centers, while preserving their original rank order.
    tails = xp.cumulative_sum(count) + centers
    padded = xp.concat((slot, xp.full_like(count, width)))
    position = xp_index_iota(padded)
    owner = xp.searchsorted(tails, position)
    final = position == xp_take_rows(tails, owner)
    rank = xp_take_rows(padded, position - owner)
    end = xp.where(final, width, rank)
    following = xp.where(final, 0, rank + 1)
    origin = xp.zeros((1,), dtype=rank.dtype, device=rank.device)
    start = xp.concat((origin, following))[:-1]
    return owner, start, end


def vacant_rows(
    count: Array,
    slot: Array | None,
    atype: Array,
    empty: Array,
) -> tuple[Array, Array, Array, Array] | None:
    """Return owners, values, counts and first slots of equal vacant runs.

    Occupied slots are ordered by center and rank, with ``count`` entries
    per center. A missing slot reads the corresponding row of the table with shape
    (ntypes, width, channels). Only nonzero rows contribute to the moment
    contraction.
    """
    # Each occupied position is unique. At capacity every slot is present.
    capacity = count.shape[0] * empty.shape[1]
    if (
        slot is not None
        and isinstance(slot.shape[0], int)
        and isinstance(capacity, int)
        and slot.shape[0] == capacity
    ):
        return None
    xp = array_api_compat.array_namespace(empty)
    active = xp.any(empty != 0, axis=-1)
    change = xp.any(empty[:, 1:, :] != empty[:, :-1, :], axis=-1)
    boundary = xp.ones_like(active[:, :1])
    starts = active & xp.concat((boundary, change), axis=1)
    ends = active & xp.concat((change, boundary), axis=1)

    def prefix(mask: Array) -> Array:
        flags = xp.astype(xp.reshape(mask, (-1,)), xp.int64)
        return xp_prefix_sum(flags)

    # A gap [lo, hi) intersects the runs starting before hi, except those
    # ending before lo. Prefix counts give both bounds on the run index.
    begin, stop = prefix(starts), prefix(ends)
    center, lo, hi = vacant_intervals(count, slot, empty.shape[1])
    base = xp.astype(atype, xp.int64, copy=False) * empty.shape[1]
    offset = base if slot is None else xp_take_rows(base, center)
    lo, hi = lo + offset, hi + offset
    first = xp_take_rows(stop, lo)
    limit = xp_take_rows(begin, hi)
    size = xp.where(hi > lo, limit - first, xp.zeros_like(first))
    gap, run = expand_ranges(limit, size)
    if isinstance(gap.shape[0], int) and gap.shape[0] == 0:
        return None

    # Only the interior boundaries separate slots. Inverting the two
    # prefix counts returns the first and last slot of each intersecting run.
    start = xp.searchsorted(begin[1:-1], run, side="right")
    end = xp.searchsorted(stop[1:-1], run, side="right") + 1
    left = xp.maximum(start, xp_take_rows(lo, gap))
    right = xp.minimum(end, xp_take_rows(hi, gap))
    extra = xp_take_rows(xp.reshape(empty, (-1, empty.shape[-1])), left)
    owner = xp_take_rows(center, gap)
    return owner, extra, right - left, left % empty.shape[1]


def finalize_neighbor_graph(
    graph: NeighborGraph,
    n_nodes: int,
    *,
    atype: Array,
    pair_excl: PairExclusions | None,
    compact: bool,
    with_csr: bool,
    canonicalize: bool = False,
    destination_sorted: bool = False,
    destination_row_ptr: Array | None = None,
    presorted: bool = False,
) -> NeighborGraph:
    """Apply pair exclusions before attaching CSR views to a search result.

    The input graph carries geometric edges and any guards, without CSR.
    A destination-major search may supply the offsets of its active prefix.
    Masking pairs invalidates those offsets and can leave holes in that prefix.
    Stable compaction restores a contiguous prefix without changing its order.
    A search can declare a grouped prefix with presorted while reserving
    destination_sorted for an explicit ordering guarantee.
    """
    if pair_excl is not None:
        xp = array_api_compat.array_namespace(graph.edge_mask)
        types = xp.asarray(atype, device=graph.edge_mask.device)
        filtered = apply_pair_exclusion(
            graph, xp.reshape(types, (-1,)), pair_excl, compact=compact
        )
        if filtered is not graph:
            presorted = presorted and compact
            destination_sorted = destination_sorted and compact
            destination_row_ptr = None
        graph = filtered
    if not (with_csr or canonicalize):
        return graph
    return attach_edge_csr(
        graph,
        n_nodes,
        canonicalize=canonicalize,
        destination_sorted=destination_sorted,
        destination_row_ptr=destination_row_ptr,
        presorted=presorted,
    )


def ranked_image_graph(
    edges: ImageEdges,
    atype: Array,
    rcut: float,
    sel: list[int],
    *,
    pair_excl: PairExclusions | None,
    edge_dtype: Any,
    coord_dtype: Any | None = None,
    sort_neighbors: bool = False,
    mixed_types: bool = True,
    assigned_slots: bool = False,
    occupied: Array | None = None,
    distance: Array | None = None,
    with_csr: bool = False,
) -> NeighborGraph:
    """Bind selected images at the precisions of the descriptor and its input.

    A mixed parent row allocates species quotas from surviving images.
    Final species blocks retain their columns through masking and pair
    exclusions. A hole always has a safe lookup index.
    CSR views are attached after exclusions and any distance reordering.
    """
    xp = array_api_compat.array_namespace(atype)
    nf, nloc = atype.shape
    centers, dst, src, source = edges.centers, edges.dst, edges.src, edges.images
    if coord_dtype is None:
        coord_dtype = centers.dtype
    sources = xp.astype(source, coord_dtype, copy=False) if edge_dtype is None else None
    vectors, physical = edge_displacements(
        source,
        xp_take_rows(centers, dst),
        coord_dtype if edge_dtype is None else edge_dtype,
        coord_dtype,
    )
    if distance is not None and not mixed_types:
        occupied = xp.isfinite(distance)
    graph = NeighborGraph(
        n_node=xp.full((nf,), nloc, dtype=xp.int64, device=atype.device),
        edge_index=xp.stack((src, dst)),
        edge_vec=vectors,
        edge_mask=xp.ones_like(src, dtype=xp.bool) if occupied is None else occupied,
        destination_sorted=True,
        selection=NeighborSelection(
            sum(sel),
            xp.astype(centers, coord_dtype, copy=False),
            physical,
            preserve_holes=not sort_neighbors,
            sources=sources,
            assigned_slots=tuple(sel) if assigned_slots else None,
        ),
    )
    if occupied is not None and not mixed_types and not assigned_slots:
        graph.edge_mask = ordered_type_mask(graph, xp.reshape(atype, (-1,)), sel)
    if distance is not None:
        graph.edge_mask &= distance <= rcut
    return finalize_ranked_graph(
        graph,
        atype,
        pair_excl,
        sort_neighbors=sort_neighbors,
        distance=distance,
        has_holes=occupied is not None,
        with_csr=with_csr,
    )


def finalize_ranked_graph(
    graph: NeighborGraph,
    atype: Array,
    pair_excl: PairExclusions | None,
    *,
    sort_neighbors: bool,
    distance: Array | None = None,
    has_holes: bool = False,
    with_csr: bool = False,
) -> NeighborGraph:
    """Apply pair exclusions to selected slots before optional ordering and CSR."""
    xp = array_api_compat.array_namespace(atype)
    nf, nloc = atype.shape
    filtered = apply_pair_exclusion(graph, xp.reshape(atype, (-1,)), pair_excl)
    # Ranked search results already have their final physical order. A
    # masked pair retains its image and displacement. Only external rows
    # with vacant slots or a new distance check need reordering.
    compact = sort_neighbors and (distance is not None or has_holes)
    if compact:
        keep = xp.nonzero(filtered.edge_mask)[0]
        if distance is not None:
            assert graph.selection is not None
            order = nearest_neighbors(
                xp_take_rows(graph.edge_index[1, :], keep),
                xp_take_rows(distance, keep),
                nf * nloc,
                graph.selection.limit,
            )
            keep = xp_take_rows(keep, order)
        filtered = ordered_edge_view(filtered, keep)
    if not with_csr:
        return filtered
    # Center order preserves vacant ranks. An identity CSR permutation also
    # requires every occupied edge to precede all masked slots.
    active_prefix = compact or (
        filtered is graph and distance is None and not has_holes
    )
    return attach_edge_csr(
        filtered,
        nf * nloc,
        destination_sorted=filtered.destination_sorted,
        presorted=filtered.destination_sorted and active_prefix,
    )
