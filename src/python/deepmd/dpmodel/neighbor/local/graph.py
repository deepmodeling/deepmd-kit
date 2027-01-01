# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighbor graph fields and storage capacities.

The prefix occupied by frame blocks satisfies ``arange(N) < sum(n_node)``. Edge validity
is stored explicitly because exclusions can leave holes in the edge axis.
"""

from __future__ import (
    annotations,
)

import dataclasses
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import array_api_compat

from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.tensors.array_api import (
    xp_nonempty_count,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


class ImageEdges(NamedTuple):
    """Physical image pairs with flat center and owner indices.

    Centers index the node axis with shape (N, 3). Each source retains its
    image coordinate even when several images have the same owner.
    """

    centers: Array
    dst: Array
    src: Array
    images: Array
    image_shifts: Array | None = None
    """Integer shifts of source images relative to their wrapped centers."""
    stable_ids: Array | None = None
    """Persistent physical atom IDs in flat slot order for resolving ties."""


def edge_displacements(
    src_coord: Array,
    dst_coord: Array,
    edge_dtype: Any,
    coord_dtype: Any | None = None,
) -> tuple[Array, Array | None]:
    """Subtract endpoints at the precisions of the descriptor and its input.

    Rounding a displacement after subtraction can change the result of a
    strict cutoff test. The physical displacement is needed separately only
    when the descriptor uses a different precision from the coordinates.
    """
    xp = array_api_compat.array_namespace(src_coord)
    if coord_dtype is not None:
        src_coord = xp.astype(src_coord, coord_dtype, copy=False)
        dst_coord = xp.astype(dst_coord, coord_dtype, copy=False)
    if src_coord.dtype == edge_dtype:
        return src_coord - dst_coord, None
    vector = xp.astype(src_coord, edge_dtype) - xp.astype(dst_coord, edge_dtype)
    return vector, src_coord - dst_coord


@dataclass(frozen=True)
class NeighborSelection:
    """Geometry of a distance-ranked neighborhood with a per-center limit.

    The rank includes positions masked by pair exclusions. Centers retain the
    images used during selection. A change of precision between selection and
    descriptor evaluation requires the original displacements for derivatives.
    """

    limit: int
    centers: Array
    displacements: Array | None
    preserve_holes: bool = False
    """Retain excluded positions when the input is an already selected row."""
    sources: Array | None = None
    """Image positions for children evaluating geometry at different precisions."""
    vacant_type: int = -1
    """Reserved query type for vacant slots, or -1 for the descriptor's default."""
    first_atom_type: Array | None = None
    """Type at the original first slot, one per supplied physical frame."""
    assigned_slots: tuple[int, ...] | None = None
    """Physical slot layout at this level, cleared when allocating child views."""
    strain_vectors: Array | None = None
    """Physical image displacements retained while selecting paired-site responses."""


@dataclass
class NeighborGraph:
    """Local interactions on a flat node axis of length N.

    The first sum(n_node) positions hold frame blocks that may include
    masked atoms. Remaining positions are padding.

    Local models use differentiable edge displacements. Complete molecular
    frames use the coordinate leaf directly. The (2, E) edge index
    keeps each endpoint vector contiguous. The CSR views address
    the current payload through permutations. Builders may preserve incoming
    order or apply a stable destination-major canonicalization. Consumers must
    apply ``edge_mask`` even inside a CSR row.
    """

    n_node: Array
    """(nf,) int  nodes per frame (single-rank: local atoms; multi-rank: local+halo)."""
    edge_index: Array
    """(2, E) int  [src, dst]; src = neighbor, dst = center; both in [0, N)."""
    edge_vec: Array
    """(E, 3) float  r_src - r_dst (neighbor - center); the local displacement leaf."""
    edge_mask: Array
    """(E,) bool  True for active edges. Excluded and padded slots are false."""
    n_local: Array | None = None
    """(nf,) int  multi-rank owned-vs-halo split; owned = first n_local[f]. None = all local."""
    n_global: Array | None = field(default=None, kw_only=True)
    """(nf,) int  owned model atoms across all ranks, solely for intensive quantities."""
    destination_order: Array | None = field(default=None, kw_only=True)
    """(E,) edge permutation grouped by destination; same dtype as edge_index."""
    destination_row_ptr: Array | None = field(default=None, kw_only=True)
    """(N + 1,) int64 offsets into ``destination_order``."""
    source_order: Array | None = field(default=None, kw_only=True)
    """(E,) source-grouped edge permutation; same dtype as edge_index."""
    source_row_ptr: Array | None = field(default=None, kw_only=True)
    """(N + 1,) int64 CSR offsets into ``source_order``."""
    selection: NeighborSelection | None = field(default=None, kw_only=True)
    """Selection before pair exclusions, or None for a full neighborhood."""
    token_mask: Array | None = field(default=None, kw_only=True)
    """Boolean mask with shape (nf, width + 2) in original column order, including BOS and EOS."""
    coord: Array | None = field(default=None, kw_only=True)
    """Complete nonperiodic molecules evaluated directly on the flat coordinate axis."""
    destination_sorted: bool = field(default=False, kw_only=True)
    """Whether destinations are grouped and any attached CSR has identity order.

    Ranked rows may contain masked interior slots when there is no CSR.
    """

    def zero_edge_response(self) -> Array:
        """Represent the geometry term of a feature with no interactions.

        An empty sum of squared displacements has exactly zero first and
        second derivatives on the edge axis. It reads no displacement values
        and leaves any other contributions to the energy differentiable.
        """
        xp = array_api_compat.array_namespace(self.edge_vec)
        return xp.sum(xp.square(self.edge_vec[:0]))

    def mask_edges(self, keep: Array) -> NeighborGraph:
        """Filter edges without changing the layout.

        CSR row pointers depend on the valid set. Ranked rows retain the
        positions of masked edges, whereas a full neighborhood can lose
        its contiguous active prefix.
        """
        xp = array_api_compat.array_namespace(self.edge_mask)
        mask = xp.logical_and(self.edge_mask, xp.astype(keep, xp.bool, copy=False))
        return dataclasses.replace(
            self,
            edge_mask=mask,
            destination_order=None,
            destination_row_ptr=None,
            source_order=None,
            source_row_ptr=None,
            destination_sorted=self.selection is not None and self.destination_sorted,
        )


@dataclass
class GraphLayout:
    """Optional edge capacity and guards for dynamic edge counts."""

    edge_capacity: int | None = None
    min_edges: int = 2

    def edge_guards(self, n_nodes: int) -> int:
        """A masked edge still requires an addressable endpoint."""
        if self.edge_capacity is not None:
            if self.edge_capacity > 0 and n_nodes == 0:
                raise ValueError(
                    f"edge_capacity={self.edge_capacity} requires at least one node"
                )
            return 0
        return xp_nonempty_count(n_nodes, self.min_edges)


def isolated_graph(
    ntypes: int,
    *,
    reference: Array,
    limit: int | None = None,
    precision: str | None = None,
) -> NeighborGraph:
    """Build an isolated reference frame per atom type.

    A ranked descriptor evaluates vacant slots at its own edge precision.
    For mixed precisions it retains the image coordinate axis. A full
    neighborhood uses masked guards for the dynamic edge axis.
    """
    xp = array_api_compat.array_namespace(reference)
    device = array_api_compat.device(reference)
    dtype = reference.dtype
    selection = None
    if limit is not None:
        if precision is not None:
            dtype = get_xp_precision(xp, precision)
        selection = NeighborSelection(
            limit,
            xp.zeros((ntypes, 3), dtype=reference.dtype, device=device),
            None,
            sources=xp.zeros((0, 3), dtype=dtype, device=device)
            if precision is None
            else None,
        )
    guards = GraphLayout().edge_guards(ntypes) if selection is None else 0
    return NeighborGraph(
        n_node=xp.ones((ntypes,), dtype=xp.int64, device=device),
        edge_index=xp.zeros((2, guards), dtype=xp.int64, device=device),
        edge_vec=xp.zeros((guards, 3), dtype=dtype, device=device),
        edge_mask=xp.zeros((guards,), dtype=xp.bool, device=device),
        destination_sorted=True,
        selection=selection,
    )


def pad_and_guard_edges(
    edge_index: Array,
    edge_vec: Array,
    capacity: int | None,
    min_edges: int = 2,
    pad_value: int = 0,
) -> tuple[Array, Array, Array]:
    """Append padding/guard edges as a contiguous suffix and build edge_mask.

    Real edges (``edge_index``/``edge_vec``) stay at the front (compact layout).
    Dummy edges point at node ``pad_value`` (in-range) with zero ``edge_vec``.

    Parameters
    ----------
    edge_index
        (2, E_real) ``[src, dst]`` node endpoints of the real edges.
    edge_vec
        (E_real, 3) per-edge displacement of the real edges.
    capacity
        A dynamic axis (``None``) appends ``min_edges`` masked entries to
        provide a lower bound for export. An integer pads the axis to the
        specified capacity and raises ``ValueError`` on overflow.
    min_edges
        Number of dummy edges appended when ``capacity is None``.
    pad_value
        Node index the dummy edges point at (must be in range).

    Returns
    -------
    edge_index
        (2, target) padded edge endpoints.
    edge_vec
        (target, 3) padded edge displacements (dummy rows zero).
    edge_mask
        (target,) boolean mask, ``True`` for the real-edge prefix.
    """
    xp = array_api_compat.array_namespace(edge_index)
    dev = array_api_compat.device(edge_index)
    e_real = edge_index.shape[1]
    if capacity is None and isinstance(min_edges, int) and min_edges == 0:
        return edge_index, edge_vec, xp.ones((e_real,), dtype=xp.bool, device=dev)
    if capacity is None:
        # A padded displacement has three contiguous components per edge.
        # Its element count must fit a signed tensor index, including when
        # a shorter cutoff selects a dynamic subset of the padded rows.
        if not isinstance(e_real, int) and array_api_compat.is_torch_array(edge_index):
            import torch

            torch._constrain_as_size(
                e_real, min=0, max=torch.iinfo(torch.int64).max // 3 - min_edges
            )
        target = e_real + min_edges
    else:
        if e_real > capacity:
            raise ValueError(
                f"edge overflow: {e_real} real edges > edge_capacity {capacity}"
            )
        target = capacity
    n_pad = target - e_real
    pad_idx = xp.full((2, n_pad), pad_value, dtype=edge_index.dtype, device=dev)
    pad_vec = xp.zeros((n_pad, 3), dtype=edge_vec.dtype, device=dev)
    ei = xp.concat([edge_index, pad_idx], axis=1)
    ev = xp.concat([edge_vec, pad_vec], axis=0)
    edge_mask = xp.concat(
        (
            xp.ones((e_real,), dtype=xp.bool, device=dev),
            xp.zeros((n_pad,), dtype=xp.bool, device=dev),
        )
    )
    return ei, ev, edge_mask


def frame_id_from_n_node(n_node: Array, n_total: int | None = None) -> Array:
    """Assign flat nodes to frames using cumulative node counts.

    Parameters
    ----------
    n_node
        Per-frame node counts with shape (nf,).
    n_total
        Length of the flat node axis, including optional padding. The eager
        default uses ``int(sum(n_node))``. Pass the axis length explicitly
        during tracing to avoid reading the sum on the host. Padding nodes
        belong to the last frame so per-frame reductions stay in range.

    Returns
    -------
    frame_id
        Frame index of each flat node, compact-prefix frame-major.
        Shape ``(n_total,)`` int64 (``n_total = sum(n_node)`` when not padded).
    """
    xp = array_api_compat.array_namespace(n_node)
    dev = array_api_compat.device(n_node)
    n_node = xp.astype(n_node, xp.int64, copy=False)
    if n_total is None:
        n_total = int(xp.sum(n_node))
    idx = xp.arange(n_total, dtype=xp.int64, device=dev)
    boundaries = xp.cumulative_sum(n_node)  # (nf,) upper bounds, exclusive
    frame_id = xp.astype(xp.searchsorted(boundaries, idx, side="right"), xp.int64)
    # Attribute padding to the final frame. Construct its index from the
    # tensor so that export preserves the dynamic frame count.
    last_frame = xp.sum(xp.ones_like(n_node)) - 1
    return xp.minimum(frame_id, xp.astype(last_frame, xp.int64))


def append_isolated_frames(
    graph: NeighborGraph, n_total: int, count: int
) -> NeighborGraph:
    """Append ``count`` single-node frames without edges after the node axis.

    The new nodes take the positions ``[n_total, n_total + count)`` of the
    flat node axis, each as a frame of one owned node and no neighbors, so
    every edge-indexed field of the graph stays valid unchanged. A padding
    suffix of the compact-prefix layout, ``[sum(n_node), n_total)``, becomes
    one frame of its own without owned nodes, so that the frame bookkeeping
    keeps assigning every position of the extended axis to its frame. The
    compressed-sparse-row offsets, when present, gain empty rows. The
    coordinates of isolated nodes are at the origin.

    Parameters
    ----------
    graph
        Neighbor graph of the real frames.
    n_total
        Size of the flat node axis of ``graph``, padding included.
    count
        Number of isolated nodes to append.

    Returns
    -------
    NeighborGraph
        A ``dataclasses.replace`` copy with the extended frame bookkeeping.
    """
    xp = array_api_compat.array_namespace(graph.n_node)
    device = array_api_compat.device(graph.n_node)
    n_node = xp.astype(graph.n_node, xp.int64, copy=False)
    padding = xp.reshape(n_total - xp.sum(n_node), (1,))
    ones = xp.ones((count,), dtype=n_node.dtype, device=device)

    def append_origins(coord: Array) -> Array:
        origins = xp.zeros((count, 3), dtype=coord.dtype, device=device)
        return xp.concat((coord, origins), axis=0)

    fields = {"n_node": xp.concat([n_node, padding, ones])}
    if graph.coord is not None:
        fields["coord"] = append_origins(graph.coord)
    if graph.selection is not None:
        fields["selection"] = dataclasses.replace(
            graph.selection, centers=append_origins(graph.selection.centers)
        )
    for name in ("n_local", "n_global"):
        counts = getattr(graph, name)
        if counts is not None:
            fields[name] = xp.concat(
                [
                    counts,
                    xp.zeros((1,), dtype=counts.dtype, device=device),
                    xp.ones((count,), dtype=counts.dtype, device=device),
                ]
            )
    for name in ("destination_row_ptr", "source_row_ptr"):
        row_ptr = getattr(graph, name)
        if row_ptr is not None:
            fields[name] = xp.concat([row_ptr, xp.broadcast_to(row_ptr[-1:], (count,))])
    return dataclasses.replace(graph, **fields)


def count_frame_nodes(
    n_node: Array, mask: Array, n_local: Array | None = None
) -> Array:
    """Count selected nodes in each frame's owned prefix.

    Prefix differences stop at the frame boundaries even if the mask
    includes rows from the unused capacity after the last frame.
    """
    xp = array_api_compat.array_namespace(n_node, mask)
    n_node = xp.astype(n_node, xp.int64, copy=False)
    end = xp.cumulative_sum(n_node)
    start = end - n_node
    if n_local is not None:
        end = start + xp.astype(n_local, xp.int64, copy=False)
    prefix = xp.cumulative_sum(xp.astype(mask, xp.int64), include_initial=True)
    return xp.take(prefix, end, axis=0) - xp.take(prefix, start, axis=0)


def node_ownership_mask(
    n_node: Array, n_local: Array, n_total: int, *, frame_id: Array | None = None
) -> Array:
    """Return the owned-node mask for a local-plus-halo graph."""
    return owned_node_indices(n_node, n_local, n_total, frame_id=frame_id)[1]


def owned_node_indices(
    n_node: Array, n_local: Array, n_total: int, *, frame_id: Array | None = None
) -> tuple[Array, Array]:
    """Locate nodes within frames and identify owned rows.

    Each frame occupies one contiguous block of ``n_node[f]`` nodes, with its
    ``n_local[f]`` owned nodes first and halo nodes after them.

    Parameters
    ----------
    n_node
        Total node counts per frame with shape ``(nf,)``.
    n_local
        Owned node counts per frame with shape ``(nf,)``.
    n_total
        Size of the flat node axis.
    frame_id
        Optional precomputed frame indices for the same node capacity.

    Returns
    -------
    Array
        Index within the frame for each node.
    Array
        Boolean ownership mask with shape ``(n_total,)``.
    """
    xp = array_api_compat.array_namespace(n_node, n_local)
    device = array_api_compat.device(n_node)
    n_node = xp.astype(n_node, xp.int64, copy=False)
    n_local = xp.astype(n_local, xp.int64, copy=False)
    node_index = xp.arange(n_total, dtype=xp.int64, device=device)
    if frame_id is None:
        frame_id = frame_id_from_n_node(n_node, n_total=n_total)
    frame_end = xp.cumulative_sum(n_node)
    frame_start = frame_end - n_node
    index_in_frame = node_index - xp.take(frame_start, frame_id, axis=0)
    local_count = xp.take(n_local, frame_id, axis=0)
    return index_in_frame, index_in_frame < local_count


def apply_pair_exclusion(
    graph: NeighborGraph,
    atype: Array,
    pair_excl: PairExclusions | None,
    *,
    compact: bool = False,
) -> NeighborGraph:
    """Exclude type pairs from a graph.

    Model-level ``pair_exclude_types`` and descriptor-level ``exclude_types``
    use the same type lookup on their respective neighborhoods. An empty
    exclusion set leaves the graph unchanged.

    Parameters
    ----------
    graph
        The neighbor graph.
    atype
        Flat node types with shape (N,). Virtual nodes have no active edges.
    pair_excl
        The ``PairExclusions`` holding the excluded (ti, tj) set.
    compact
        If true, drop masked edges and return a dynamic edge axis.
        Ranked neighborhoods require the default fixed slot positions.

    Returns
    -------
    NeighborGraph
        A ``dataclasses.replace`` copy (or the original ``graph`` on early
        exit) with the exclusion applied. Existing CSR views are cleared
        because their row pointers depend on the valid-edge mask.

    Notes
    -----
    The native ``applyPairExclusion`` uses the same flat table index
    ``atype[dst] * (ntypes + 1) + atype[src]`` for each edge.
    """
    if pair_excl is None or pair_excl.excluded_pair_count == 0:
        return graph
    if compact and graph.selection is not None:
        raise ValueError("Pair exclusions must preserve ranked neighbor positions.")
    xp = array_api_compat.array_namespace(graph.edge_mask)
    keep = (
        pair_excl.edge_keep_mask(graph.edge_index, atype)
        if atype.shape[0]
        else xp.zeros_like(graph.edge_mask)
    )
    out = graph.mask_edges(keep)
    if not compact:
        return out

    (edges,) = xp.nonzero(out.edge_mask)
    return dataclasses.replace(
        out,
        edge_index=xp.take(out.edge_index, edges, axis=1),
        edge_vec=xp.take(out.edge_vec, edges, axis=0),
        edge_mask=xp.take(out.edge_mask, edges, axis=0),
    )


def compact_nodes(
    graph: NeighborGraph, node_mask: Array
) -> tuple[NeighborGraph, Array]:
    """Renumber a graph onto the subset of its nodes selected by a mask.

    Padded atoms are isolated. Removing them in frame order leaves the
    real nodes of each frame in one contiguous block.

    Parameters
    ----------
    graph : NeighborGraph
        Graph whose node axis is to be compacted. It must carry no edge
        incident on a masked-out node, and no multi-rank halo split.
    node_mask : Array
        Boolean mask over the flat node axis with shape ``(N,)``, ``True`` for
        the nodes to retain.

    Returns
    -------
    NeighborGraph
        The graph over the retained nodes, with ``n_node`` recounted and
        ``edge_index`` renumbered. CSR views retain their edge order.
    Array
        Positions of the retained nodes on the original axis, shape
        ``(n_kept,)``. Gathering a per-node tensor with it moves that tensor
        onto the compacted axis; :func:`expand_node_values` inverts it.

    Raises
    ------
    ValueError
        If the graph carries a halo split, or if a dropped node is an
        endpoint of an active edge or the center of a ranked row.
    """
    from deepmd.tensors.segments import (
        segment_sum,
    )

    if graph.n_local is not None:
        raise ValueError("cannot compact the node axis of a local-plus-halo graph")
    xp = array_api_compat.array_namespace(graph.n_node, node_mask)
    n_total = node_mask.shape[0]

    keep_index = xp.reshape(xp.nonzero(node_mask)[0], (-1,))
    if keep_index.shape[0] == 0:
        if bool(xp.any(graph.edge_mask)):
            raise ValueError("a graph with no nodes cannot carry an active edge")
        # A guard edge requires a valid endpoint even when its mask is false.
        graph = dataclasses.replace(
            graph,
            edge_index=graph.edge_index[:, :0],
            edge_vec=graph.edge_vec[:0, :],
            edge_mask=graph.edge_mask[:0],
        )
    renumber = xp.cumulative_sum(xp.astype(node_mask, xp.int64)) - 1
    # A tensor sentinel avoids a host transfer during graph construction.
    renumber = xp.where(node_mask, renumber, xp.full_like(renumber, -1))

    frame_id = frame_id_from_n_node(graph.n_node, n_total=n_total)
    n_node = xp.astype(
        segment_sum(xp.astype(node_mask, xp.int64), frame_id, graph.n_node.shape[0]),
        graph.n_node.dtype,
    )

    edge_index = xp.take(renumber, xp.reshape(graph.edge_index, (-1,)), axis=0)
    edge_index = xp.reshape(edge_index, graph.edge_index.shape)
    # A dropped node with an edge would leave -1 behind on a real edge, which
    # would silently address the last node of the compacted axis downstream.
    dropped = edge_index < 0
    invalid = xp.any(dropped & graph.edge_mask[None, :])
    if graph.selection is not None:
        # An inactive ranked slot belongs to its original center. Assigning
        # a dropped center to row zero would alter that row's quota.
        invalid = invalid | xp.any(dropped[1, :])
    if bool(invalid):
        raise ValueError(
            "cannot compact a node that still carries an edge or a ranked row"
        )
    edge_index = xp.astype(
        xp.maximum(edge_index, xp.full_like(edge_index, 0)), graph.edge_index.dtype
    )

    # Removing isolated nodes deletes empty rows. The monotone renumbering
    # preserves both edge permutations, including masked slots in the suffix.
    fields = {}
    for endpoint in ("destination", "source"):
        row_ptr = getattr(graph, f"{endpoint}_row_ptr")
        if row_ptr is not None:
            fields[f"{endpoint}_row_ptr"] = xp.concat(
                [xp.take(row_ptr, keep_index, axis=0), row_ptr[-1:]]
            )
        order = getattr(graph, f"{endpoint}_order")
        if order is not None and keep_index.shape[0] == 0:
            fields[f"{endpoint}_order"] = order[:0]
    if graph.coord is not None:
        fields["coord"] = xp.take(graph.coord, keep_index, axis=0)
    if graph.selection is not None:
        selected = graph.selection
        geometry = {"centers": xp.take(selected.centers, keep_index, axis=0)}
        if keep_index.shape[0] == 0:
            for name in ("displacements", "sources"):
                value = getattr(selected, name)
                if value is not None:
                    geometry[name] = value[:0]
        fields["selection"] = dataclasses.replace(selected, **geometry)
    compacted = dataclasses.replace(
        graph, n_node=n_node, edge_index=edge_index, **fields
    )
    return compacted, keep_index


def expand_node_values(values: Array, keep_index: Array, n_total: int) -> Array:
    """Scatter a compacted per-node tensor back onto a padded node axis.

    Inverse of the gather that :func:`compact_nodes` describes. Positions the
    compaction dropped read as zero, which is what the dropped nodes
    contributed to every physical quantity in the first place.

    Parameters
    ----------
    values : Array
        Per-node tensor on the compacted axis with shape ``(n_kept, ...)``.
    keep_index : Array
        Positions of the retained nodes, as returned by :func:`compact_nodes`.
    n_total : int
        Size of the padded node axis to scatter onto.

    Returns
    -------
    Array
        Tensor of shape ``(n_total, ...)``.
    """
    from deepmd.tensors.segments import (
        segment_sum,
    )

    # The compaction index is injective. A copy preserves Boolean masks
    # on CUDA, where a deterministic reduction promotes Boolean sums.
    if array_api_compat.is_torch_array(values):
        padded = values.new_zeros((n_total, *values.shape[1:]))
        return padded.index_copy_(0, keep_index, values)
    return segment_sum(values, keep_index, n_total)


def node_validity_mask(n_node: Array, n_total: int) -> Array:
    """Select positions inside frame blocks, including negative-type placeholders.

    Frame blocks occupy the first ``sum(n_node)`` positions on the node axis.

    Parameters
    ----------
    n_node
        Per-frame block lengths with shape (nf,).
    n_total
        Size of the (possibly padded) flat node axis ``N``.

    Returns
    -------
    mask
        Boolean mask with shape (n_total,), false beyond the frame blocks.
    """
    xp = array_api_compat.array_namespace(n_node)
    idx = xp.arange(n_total, dtype=xp.int64, device=array_api_compat.device(n_node))
    return idx < xp.sum(n_node, dtype=xp.int64)
