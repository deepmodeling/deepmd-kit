# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-agnostic edge-graph neighbor-list contract (NeighborGraph) and its
length policy (GraphLayout). See the design discussion wanghan-iapcm/deepmd-kit#4.

Node validity (real vs padding) is NOT a stored field: it is derived as
``arange(N) < sum(n_node)`` because ``n_node`` already encodes the real-node
count and the layout is compact-prefix (real nodes first, padding suffix).
``edge_mask`` IS stored because there is no per-axis edge count to derive it from.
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
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    xp_nonempty_count,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )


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


@dataclass
class NeighborGraph:
    """Edge-graph neighbor list. Node axis is flat ``N = sum(n_node)``.

    Local models use differentiable edge displacements. Complete molecular
    frames use the coordinate leaf directly. The ``(2, .)`` layout of edge and
    angle indices keeps each index vector contiguous. The CSR views address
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
    """(E,) bool  real (1) vs padding (0). Always stored (no n_edge to derive from)."""
    n_local: Array | None = None
    """(nf,) int  multi-rank owned-vs-halo split; owned = first n_local[f]. None = all local."""
    n_global: Array | None = field(default=None, kw_only=True)
    """(nf,) int  owned model atoms across all ranks, solely for intensive quantities."""
    angle_index: Array | None = None
    """(2, A) int  [edge_a, edge_b] sharing a center; into [0, E). None if no angles."""
    angle_mask: Array | None = None
    """(A,) bool  real vs padding on the angle axis. None if no angles."""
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
    token_positions: Array | None = field(default=None, kw_only=True)
    """Token positions including special sites for a molecular sequence."""
    coord: Array | None = field(default=None, kw_only=True)
    """Complete nonperiodic molecules evaluated directly on the flat coordinate axis."""
    destination_sorted: bool = field(default=False, kw_only=True)
    """Whether destinations are grouped and any attached CSR has identity order.

    Ranked rows may contain masked interior slots when there is no CSR.
    """

    @property
    def global_count(self) -> Array:
        """Use positive global, then owned, then total node counts per frame."""
        xp = array_api_compat.array_namespace(self.n_node)
        count = self.n_node
        for owned in (self.n_local, self.n_global):
            if owned is not None:
                count = xp.where(owned > 0, owned, count)
        return count

    def mask_edges(self, keep: Array) -> NeighborGraph:
        """Filter edges and their incident angles without changing the layout.

        CSR row pointers depend on the valid set. Ranked rows retain the
        positions of masked edges, whereas a full neighborhood can lose
        its contiguous active prefix.
        """
        xp = array_api_compat.array_namespace(self.edge_mask)
        mask = xp.logical_and(self.edge_mask, xp.astype(keep, xp.bool, copy=False))
        return dataclasses.replace(
            self,
            edge_mask=mask,
            angle_mask=self._masked_angles(mask),
            destination_order=None,
            destination_row_ptr=None,
            source_order=None,
            source_row_ptr=None,
            destination_sorted=self.selection is not None and self.destination_sorted,
        )

    def _masked_angles(self, edge_mask: Array) -> Array | None:
        """An angle survives only if both constituent edges survive."""
        index, valid = self.angle_index, self.angle_mask
        if index is None and valid is None:
            return None
        if index is None or valid is None:
            raise ValueError(
                "angle_index and angle_mask must both be set or both be None"
            )
        if index.ndim != 2 or index.shape[0] != 2:
            raise ValueError(f"angle_index must have shape (2, A), got {index.shape}")
        if valid.shape != (index.shape[1],):
            raise ValueError(
                f"angle_index {index.shape} and angle_mask {valid.shape} disagree on A"
            )
        xp = array_api_compat.array_namespace(edge_mask)
        keep = xp.take(edge_mask, index[0, :], axis=0) & xp.take(
            edge_mask, index[1, :], axis=0
        )
        return xp.where(keep, valid, xp.zeros_like(valid))


@dataclass
class GraphLayout:
    """Length policy: the only torch/jax difference. None => dynamic axis (torch);
    int => static capacity (jax/paddle padding target).
    """

    edge_capacity: int | None = None
    angle_capacity: int | None = None
    node_capacity: int | None = None
    frame_capacity: int | None = None
    min_edges: int = 2

    def edge_guards(self, n_nodes: int) -> int:
        """Dynamic guards require an addressable node zero even when masked."""
        if self.edge_capacity is not None:
            return 0
        return xp_nonempty_count(n_nodes, self.min_edges)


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
        Target edge-axis length ``E_max``. ``None`` (torch dynamic) appends
        exactly ``min_edges`` masked dummy edges so the axis has a known lower
        bound and shape-stable guards for export; an int (jax static) pads to
        ``E_max = capacity`` and raises ``ValueError`` on overflow.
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
    arange = xp.arange(target, dtype=edge_index.dtype, device=dev)
    edge_mask = arange < e_real
    return ei, ev, edge_mask


def pad_and_guard_angles(
    angle_index: Array,
    angle_capacity: int | None = None,
    min_angles: int = 2,
    pad_value: int = 0,
) -> tuple[Array, Array]:
    """Append padding/guard angles as a contiguous suffix and build angle_mask.

    Real angles (``angle_index``) stay at the front (compact layout).
    Dummy angles point at edge ``pad_value`` (in-range).

    Parameters
    ----------
    angle_index
        (2, A_real) ``[edge_a, edge_b]`` edge endpoints of the real angles.
    angle_capacity
        Target angle-axis length ``A_max``. ``None`` (torch dynamic) appends
        exactly ``min_angles`` masked dummy angles so the axis has a known lower
        bound and shape-stable guards for export; an int (jax static) pads to
        ``A_max = angle_capacity`` and raises ``ValueError`` on overflow.
    min_angles
        Number of dummy angles appended when ``angle_capacity is None``.
    pad_value
        Edge index the dummy angles point at (must be in range).

    Returns
    -------
    angle_index
        (2, target) padded angle endpoints.
    angle_mask
        (target,) boolean mask, ``True`` for the real-angle prefix.
    """
    xp = array_api_compat.array_namespace(angle_index)
    dev = array_api_compat.device(angle_index)
    a_real = angle_index.shape[1]
    if angle_capacity is None:
        n_pad = min_angles
    else:
        if a_real > angle_capacity:
            raise ValueError(
                f"angle overflow: {a_real} real angles > angle_capacity {angle_capacity}"
            )
        n_pad = angle_capacity - a_real
    pad_idx = xp.full((2, n_pad), pad_value, dtype=angle_index.dtype, device=dev)
    ai = xp.concat([angle_index, pad_idx], axis=1)
    # The number of pairs and guards can both be data-dependent under export.
    valid = xp.ones((a_real,), dtype=xp.bool, device=dev)
    padding = xp.zeros((n_pad,), dtype=xp.bool, device=dev)
    return ai, xp.concat([valid, padding], axis=0)


def frame_id_from_n_node(n_node: Array, n_total: int | None = None) -> Array:
    """Node->frame map for a flat node axis: ``repeat(arange(nf), n_node)``.

    Uses ``searchsorted(cumulative_sum(n_node), arange(N), side="right")``
    or JAX's fixed-output-length ``repeat``. The JAX form supports symbolic
    frame and node dimensions during StableHLO export.

    Parameters
    ----------
    n_node
        Per-frame node counts.  Shape ``(nf,)``.
    n_total
        Size of the (possibly padded) flat node axis ``N``.  ``None`` (the
        numpy/eager default) falls back to ``int(sum(n_node))``; pass a STATIC
        value to keep the function trace-friendly under jax.jit / export, where
        ``int()`` on the traced sum is not allowed (mirrors
        :func:`node_validity_mask`).  Padding nodes ``[sum(n_node), n_total)``
        are CLAMPED to the last frame (``nf - 1``) so a downstream
        ``segment_sum(..., num_segments=nf)`` stays in range; they carry no real
        edge, so this assignment is unused downstream.

    Returns
    -------
    frame_id
        Frame index of each flat node, compact-prefix frame-major.
        Shape ``(n_total,)`` int64 (``n_total = sum(n_node)`` when not padded).
    """
    xp = array_api_compat.array_namespace(n_node)
    dev = array_api_compat.device(n_node)
    if n_total is None:
        n_total = int(xp.sum(n_node))
    if array_api_compat.is_jax_array(n_node):
        # A fixed output length makes repeat traceable with symbolic frame
        # and node axes. Its padding convention assigns remaining slots to
        # the final frame, matching the compact-prefix contract below.
        return xp.repeat(
            xp.arange(n_node.shape[0], dtype=xp.int64, device=dev),
            n_node,
            total_repeat_length=n_total,
        )
    idx = xp.arange(n_total, dtype=n_node.dtype, device=dev)
    boundaries = xp.cumulative_sum(n_node)  # (nf,) upper bounds, exclusive
    frame_id = xp.astype(xp.searchsorted(boundaries, idx, side="right"), xp.int64)
    # padding nodes (idx >= sum(n_node)) land at frame ``nf`` (OOB); clamp them to
    # the last real frame so the per-frame scatter never indexes out of range.
    # Derive ``nf - 1`` as a RUNTIME 0-d tensor (sum of ones over the frame axis)
    # rather than ``xp.asarray(n_node.shape[0] - 1)``: under symbolic make_fx /
    # torch.export, ``shape[0]`` is a SymInt and materializing it into a constant
    # tensor SPECIALIZES the frame axis -- baking the trace-time frame count into
    # every downstream per-frame reduction and breaking dynamic-``nf`` inference.
    last_frame = xp.sum(xp.ones_like(n_node)) - 1  # 0-d int == nf - 1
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
    n_node = graph.n_node
    padding = xp.reshape(n_total - xp.sum(n_node), (1,))
    ones = xp.ones((count,), dtype=n_node.dtype, device=device)

    def append_origins(coord: Array) -> Array:
        origins = xp.zeros((count, 3), dtype=coord.dtype, device=device)
        return xp.concat((coord, origins), axis=0)

    fields = {"n_node": xp.concat([n_node, xp.astype(padding, n_node.dtype), ones])}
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


def node_ownership_mask(
    n_node: Array, n_local: Array, n_total: int, *, frame_id: Array | None = None
) -> Array:
    """Return the owned-node mask for a local-plus-halo graph.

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
        Boolean ownership mask with shape ``(n_total,)``.
    """
    xp = array_api_compat.array_namespace(n_node, n_local)
    device = array_api_compat.device(n_node)
    node_index = xp.arange(n_total, dtype=n_node.dtype, device=device)
    if frame_id is None:
        frame_id = frame_id_from_n_node(n_node, n_total=n_total)
    frame_end = xp.cumulative_sum(n_node)
    frame_start = frame_end - n_node
    index_in_frame = node_index - xp.take(frame_start, frame_id, axis=0)
    local_count = xp.take(n_local, frame_id, axis=0)
    return index_in_frame < local_count


def apply_pair_exclusion(
    graph: NeighborGraph,
    atype: Array,
    pair_excl: PairExcludeMask | None,
    *,
    compact: bool = False,
) -> NeighborGraph:
    """Canonical pair-type exclusion transform (decision #18).

    ANDs the per-edge type keep-mask into ``graph.edge_mask`` so excluded
    type pairs contribute exactly zero to every downstream ``segment_sum``.
    The search stays purely geometric; this transform is applied ONCE at the
    atomic-model seam (model-level ``pair_exclude_types``) and, for
    descriptor-level ``exclude_types``, inside the descriptor's graph
    forward. Identity (returns ``graph`` itself) when ``pair_excl`` is
    ``None`` or empty.

    Parameters
    ----------
    graph
        The neighbor graph. An angle remains valid only if both of its
        edges survive the exclusion.
    atype
        (N,) flat node types, clamped >= 0 (virtual atoms already handled
        by the caller / the builders).
    pair_excl
        The ``PairExcludeMask`` holding the excluded (ti, tj) set.
    compact
        If ``False`` (default), update the edge and angle masks in the
        existing layout, keeping shapes static for compiled paths.
        If ``True``, additionally drop masked edges so the returned graph
        has no padding on the edge axis (data-dependent shape; eager /
        dynamic-nedge only). When the graph carries angle fields, angles are
        remapped onto the compacted edge axis and any angle whose constituent
        edges were excluded is dropped. ``angle_index`` and ``angle_mask`` must
        be a consistent pair (both set or both ``None``; matching ``A``);
        anything else raises ``ValueError``. Ranked neighborhoods require
        ``compact=False`` because masked slots retain their positions.

    Returns
    -------
    NeighborGraph
        A ``dataclasses.replace`` copy (or the original ``graph`` on early
        exit) with the exclusion applied. Existing CSR views are cleared
        because their row pointers depend on the valid-edge mask.

    Notes
    -----
    The C++ inference-path mirror is ``applyPairExclusion`` in
    ``source/api_cc/include/commonPT.h``. It uses the same argument order
    (edge_index, edge_mask, atype, ...) and the same variable names
    (``type_ij``, ``keep``): it computes
    ``type_ij = atype[dst]*(ntypes+1) + atype[src]`` and ANDs the flat
    ``(ntypes+1)^2`` table lookup into ``edge_mask`` (mask-only mode; no
    compact variant on the compiled path).
    """
    import dataclasses

    if pair_excl is None or len(pair_excl.get_exclude_types()) == 0:
        return graph
    if compact and graph.selection is not None:
        raise ValueError("Pair exclusions must preserve ranked neighbor positions.")
    xp = array_api_compat.array_namespace(graph.edge_mask)
    keep = (
        pair_excl.build_edge_exclude_mask(
            graph.edge_index, xp.maximum(atype, xp.zeros_like(atype))
        )
        if atype.shape[0]
        else xp.zeros_like(graph.edge_mask)
    )
    out = graph.mask_edges(keep)
    if not compact:
        return out

    (edges,) = xp.nonzero(out.edge_mask)
    fields = {
        "edge_index": xp.take(out.edge_index, edges, axis=1),
        "edge_vec": xp.take(out.edge_vec, edges, axis=0),
        "edge_mask": xp.take(out.edge_mask, edges, axis=0),
    }
    if out.angle_mask is not None:
        # The inclusive prefix at a surviving edge is its one-based position
        # in the compacted payload. Only surviving angles index these ranks.
        rank = xp.cumulative_sum(xp.astype(out.edge_mask, out.edge_index.dtype)) - 1
        (angles,) = xp.nonzero(xp.astype(out.angle_mask, xp.bool, copy=False))
        index = xp.take(out.angle_index, angles, axis=1)
        fields["angle_index"] = xp.reshape(
            xp.take(rank, xp.reshape(index, (-1,)), axis=0), index.shape
        )
        fields["angle_mask"] = xp.take(out.angle_mask, angles, axis=0)
    return dataclasses.replace(out, **fields)


def compact_nodes(
    graph: NeighborGraph, node_mask: Array
) -> tuple[NeighborGraph, Array]:
    """Renumber a graph onto the subset of its nodes selected by a mask.

    A batch whose frames hold unequal atom counts reaches the model as a
    rectangular tensor padded with phantom atoms, and the graph builders lay
    their node axis out over that padded shape. Every builder already refuses
    an edge touching a phantom, so the phantoms survive as isolated nodes
    whose only effect is to make the network evaluate them. Dropping them here
    leaves each frame occupying exactly as many nodes as it has real atoms,
    which is the layout ``n_node`` was always able to express.

    Node order is preserved, so each frame keeps one contiguous block and the
    frame-major invariant every per-frame reduction relies on still holds.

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
        If the graph carries a halo split, or if some edge is incident on a
        node the mask drops.
    """
    import dataclasses

    from deepmd.dpmodel.neighbor.graph.segment import (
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
            angle_index=None if graph.angle_index is None else graph.angle_index[:, :0],
            angle_mask=None if graph.angle_mask is None else graph.angle_mask[:0],
        )
    # Position of each retained node on the compacted axis, and -1 for the
    # nodes that go away. Renumbering by a prefix sum keeps the frame blocks
    # contiguous and in order.
    renumber = xp.cumulative_sum(xp.astype(node_mask, xp.int64)) - 1
    # ``full_like`` keeps the sentinel a kernel argument; materializing it as a
    # 0-dim array with ``asarray`` would copy it from the host, which
    # synchronizes once per call on the graph-construction hot path.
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
    if bool(xp.any(xp.logical_and(edge_index < 0, graph.edge_mask[None, :]))):
        raise ValueError("cannot compact a node that still carries an edge")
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
    from deepmd.dpmodel.neighbor.graph.segment import (
        segment_sum,
    )

    # The compaction index is injective. A copy preserves Boolean masks
    # on CUDA, where a deterministic reduction promotes Boolean sums.
    if array_api_compat.is_torch_array(values):
        padded = values.new_zeros((n_total, *values.shape[1:]))
        return padded.index_copy_(0, keep_index, values)
    return segment_sum(values, keep_index, n_total)


def node_validity_mask(n_node: Array, n_total: int) -> Array:
    """Derive the (n_total,) real-vs-padding node mask from per-frame counts.

    Compact-prefix layout: the first ``sum(n_node)`` nodes are real, the rest
    are padding. jit-safe (no Python ``int`` cast on the traced sum).

    Parameters
    ----------
    n_node
        (nf,) per-frame REAL node counts.
    n_total
        Size of the (possibly padded) flat node axis ``N``.

    Returns
    -------
    mask
        (n_total,) boolean mask, ``True`` for the real-node compact prefix.
    """
    xp = array_api_compat.array_namespace(n_node)
    idx = xp.arange(n_total, dtype=n_node.dtype, device=array_api_compat.device(n_node))
    return idx < xp.sum(n_node)
