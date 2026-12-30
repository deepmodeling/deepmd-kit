# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dense and cell-based neighbor searches and conversion of existing lists.

Searches enumerate all candidates within the cutoff. An optional selection
limits the mixed neighborhood before pair exclusions. Periodic images use
their own displacements and refer to their owners on the flat node axis.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    xp_take_first_n,
    xp_take_rows,
)
from deepmd.dpmodel.neighbor.default import (
    _cell_candidates,
    _extend_coordinates,
    _supports_cell_list,
)

from .csr import (
    attach_edge_csr,
    masked_endpoint_csr,
)
from .graph import (
    GraphLayout,
    NeighborGraph,
    NeighborSelection,
    apply_pair_exclusion,
    pad_and_guard_edges,
)
from .selection import (
    nearest_neighbors,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        Array,
    )

    from .graph import (
        PairExcludeMask,
    )


def finalize_neighbor_graph(
    graph: NeighborGraph,
    n_nodes: int,
    *,
    atype: Array,
    pair_excl: PairExcludeMask | None,
    compact: bool,
    with_csr: bool,
    canonicalize: bool = False,
    destination_sorted: bool = False,
    destination_row_ptr: Array | None = None,
) -> NeighborGraph:
    """Apply pair exclusions before attaching CSR views to a search result.

    The input graph carries geometric edges and any guards, without CSR.
    A destination-major search may supply the offsets of its active prefix.
    Masking pairs invalidates those offsets and can leave holes in that prefix.
    Stable compaction restores a contiguous prefix without changing its order.
    """
    if pair_excl is not None:
        xp = array_api_compat.array_namespace(graph.edge_mask)
        types = xp.asarray(atype, device=array_api_compat.device(graph.edge_mask))
        filtered = apply_pair_exclusion(
            graph, xp.reshape(types, (-1,)), pair_excl, compact=compact
        )
        if filtered is not graph:
            destination_sorted = destination_sorted and compact
            destination_row_ptr = None
        graph = filtered
    if not (with_csr or canonicalize):
        return graph
    if destination_row_ptr is None:
        return attach_edge_csr(
            graph,
            n_nodes,
            canonicalize=canonicalize,
            destination_sorted=destination_sorted,
        )

    # Native searches that emit complete destination rows require only a
    # source permutation. The graph is owned by the builder until publication.
    xp = array_api_compat.array_namespace(graph.edge_index)
    graph.destination_order = xp.arange(
        graph.edge_index.shape[1],
        dtype=graph.edge_index.dtype,
        device=array_api_compat.device(graph.edge_index),
    )
    graph.destination_row_ptr = destination_row_ptr
    graph.destination_sorted = True
    graph.source_order, graph.source_row_ptr = masked_endpoint_csr(
        graph.edge_index[0, :], graph.edge_mask, n_nodes
    )
    return graph


def _graph_from_extended_pairs(
    extended_coord: Array,
    mapping: Array,
    nloc: int,
    dst: Array,
    neighbor: Array,
    layout: GraphLayout,
    *,
    edge_vec: Array | None = None,
    edge_mask: Array | None = None,
) -> NeighborGraph:
    """Map flat centers and frame-local image indices to local nodes and geometry.

    Dense searches supply the displacements used for filtering. Other inputs
    gather geometry from the original images. A supplied mask preserves every
    slot of a shape-static input; compact pairs receive the layout's guards.
    """
    xp = array_api_compat.array_namespace(extended_coord, mapping)
    dev = array_api_compat.device(extended_coord)
    nf, nall = extended_coord.shape[:2]
    # Images occupy the suffix of each extended frame. Only the source
    # endpoint needs an owner lookup, while geometry uses the image itself.
    frame = dst // nloc
    g_nei = frame * nall + neighbor
    src = frame * nloc + xp_take_rows(xp.reshape(mapping, (-1,)), g_nei)
    if edge_vec is None:
        g_cen = dst + frame * (nall - nloc)
        coord = xp.reshape(extended_coord, (nf * nall, 3))
        edge_vec = xp_take_rows(coord, g_nei) - xp_take_rows(coord, g_cen)
    if edge_mask is not None:
        src = xp.where(edge_mask, src, dst)
        edge_vec = xp.where(edge_mask[:, None], edge_vec, xp.zeros_like(edge_vec))
    edge_index = xp.stack([src, dst], axis=0)
    if edge_mask is None:
        edge_index, edge_vec, edge_mask = pad_and_guard_edges(
            edge_index, edge_vec, layout.edge_capacity, layout.edge_guards(nf * nloc)
        )
    return NeighborGraph(
        n_node=xp.full((nf,), nloc, dtype=xp.int64, device=dev),
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
    )


def from_dense_quartet(
    extended_coord: Array,
    nlist: Array,
    mapping: Array,
    layout: GraphLayout | None = None,
    compact: bool = True,
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
) -> NeighborGraph:
    """Convert a legacy extended quartet into a ghost-free NeighborGraph (CONVERTER).

    This is a backward-compat CONVERTER (World 1 -> graph): it performs NO neighbor
    search and INHERITS the ``sel`` truncation already baked into ``nlist``. Use it
    only when a caller (an MD code, or the legacy dense path) already holds a
    built quartet. In contrast, the carry-all graph builders search from RAW
    coordinates and apply NO ``sel`` truncation: :func:`build_neighbor_graph`
    (the ``neighbor_graph_method="dense"`` all-pairs route) and
    :func:`build_neighbor_graph_ase` (the ``"ase"`` O(N) cell-list route).

    For each valid neighbor slot it emits one edge with ``src = mapping[neighbor]``
    (the neighbor's LOCAL owner -> ghost-free index), ``dst = center`` (local), and
    ``edge_vec = extended_coord[neighbor] - extended_coord[center]`` (the ghost
    coordinate already carries the periodic shift). Invalid slots (``nlist == -1``)
    are dropped. Nodes are flattened with a ``frame * nloc`` offset; the edge axis
    is padded/guarded via ``pad_and_guard_edges``.

    Because every neighbor maps to a LOCAL owner, the resulting graph is ghost-free:
    forces scatter to local atoms (periodic images of the same atom sum to one owner
    through the ``src`` index), so no ``edge_scatter_index`` is needed (single-rank).

    Parameters
    ----------
    extended_coord
        (nf, nall, 3) extended (local + ghost) coordinates.
    nlist
        (nf, nloc, nsel) neighbor list into the extended atoms; -1 is padding.
    mapping
        (nf, nall) extended -> local-owner index (local atoms map to themselves).
    layout
        edge-axis length policy; ``None`` => dynamic (torch) with ``min_edges`` guards.
    compact
        If True (default), COMPACT real edges with ``nonzero`` and pad/guard via
        :func:`pad_and_guard_edges` -- the data-dependent output shape breaks
        jax.jit / torch.export. If False, emit a SHAPE-STATIC graph: every nlist
        slot becomes an edge (``E = nf * nloc * nsel``, a static shape), invalid
        slots (``nlist == -1``) get ``edge_mask=False``, zero ``edge_vec`` and a
        ``src`` pointing at the center (in-range, masked) -- so no ``nonzero`` is
        used and the converter is jit/export-traceable. The masked edges contribute
        zero in a downstream ``segment_sum``, so the descriptor output is unchanged.
    with_csr
        Whether to construct destination/source CSR views for a consumer that
        requires edge-grouped reductions.
    canonicalize
        Whether to reorder every edge field into destination-major form. Implies
        ``with_csr=True``.

    Returns
    -------
    graph
        The :class:`NeighborGraph` over the LOCAL atoms (``n_node = nloc`` per
        frame): ``edge_index`` ``[src, dst]`` in local indices, ``edge_vec`` the
        neighbor-minus-center displacement, and ``edge_mask`` flagging real edges.
    """
    if layout is None:
        layout = GraphLayout()
    if not compact and layout.edge_capacity is not None:
        raise NotImplementedError(
            "shape-static from_dense_quartet pads to E=nf*nloc*nsel; "
            "edge_capacity unsupported here"
        )
    xp = array_api_compat.array_namespace(extended_coord, nlist, mapping)
    dev = array_api_compat.device(extended_coord)
    nf, nloc, nsel = nlist.shape
    # Flattening (frame, center, slot) makes destination order intrinsic.
    dst = xp.reshape(
        xp.broadcast_to(
            xp.arange(nf * nloc, dtype=xp.int64, device=dev)[:, None],
            (nf * nloc, nsel),
        ),
        (-1,),
    )
    neighbor = xp.reshape(nlist, (-1,))
    valid = neighbor >= 0
    if compact:
        keep = xp.nonzero(valid)[0]
        dst = xp_take_rows(dst, keep)
        neighbor = xp_take_rows(neighbor, keep)
    else:
        neighbor = xp.where(valid, neighbor, xp.zeros_like(neighbor))

    graph = _graph_from_extended_pairs(
        extended_coord,
        mapping,
        nloc,
        dst,
        neighbor,
        layout,
        edge_mask=None if compact else valid,
    )
    if with_csr or canonicalize:
        graph = attach_edge_csr(
            graph, nf * nloc, canonicalize=canonicalize, destination_sorted=compact
        )
    return graph


def graph_from_dense_quartet(
    coord_ext: Array,
    atype_ext: Array,
    nlist: Array,
    mapping: Array | None,
) -> tuple[NeighborGraph, Array]:
    """Shape-static NeighborGraph + flat local center atype from a dense quartet.

    Convenience wrapper over :func:`from_dense_quartet` (``compact=False``) that
    also fills the ``mapping is None`` identity case (no-PBC, ``nall == nloc``)
    and derives the ghost-free flat local atom types ``(nf * nloc,)``.

    Parameters
    ----------
    coord_ext
        Extended coordinates, ``(nf, nall x 3)`` or ``(nf, nall, 3)``.
    atype_ext
        Extended atom types, ``(nf, nall)``.
    nlist
        Dense neighbor list into the extended atoms, ``(nf, nloc, nsel)``; ``-1``
        is padding.
    mapping
        Extended -> local-owner index, ``(nf, nall)``; ``None`` means the
        identity mapping (``nall == nloc``).

    Returns
    -------
    graph
        Shape-static :class:`NeighborGraph` over the LOCAL atoms.
    atype_local
        Flat local atom types, ``(nf * nloc,)``.
    """
    xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
    dev = array_api_compat.device(coord_ext)
    nf, nloc, _ = nlist.shape
    nall = atype_ext.shape[1]
    coord_ext_3 = xp.reshape(coord_ext, (nf, nall, 3))
    if mapping is None:
        # default identity mapping (ext == loc, e.g. no-PBC nall == nloc)
        mapping_g = xp.broadcast_to(
            xp.arange(nall, dtype=xp.int64, device=dev)[None, :], (nf, nall)
        )
    else:
        mapping_g = xp.reshape(mapping, (nf, nall))
    graph = from_dense_quartet(coord_ext_3, nlist, mapping_g, compact=False)
    atype_local = xp.reshape(xp_take_first_n(atype_ext, 1, nloc), (nf * nloc,))
    return graph, atype_local


def build_neighbor_graph(
    coord: Array,
    atype: Array,
    box: Array | None,
    rcut: float,
    layout: GraphLayout | None = None,
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
    pair_excl: PairExcludeMask | None = None,
    compact: bool = False,
) -> NeighborGraph:
    """Build a CARRY-ALL NeighborGraph DIRECTLY from coordinates (``dense`` search).

    The ``dense`` graph builder searches all pairs and retains every neighbor
    within ``rcut`` independently of the descriptor's selection counts.

    Implementation: reuse the tested periodic ghosting
    (:func:`~deepmd.dpmodel.neighbor.nlist.extend_coord_with_ghosts`) to materialise all
    periodic images within ``rcut``, then enumerate all center-neighbor pairs within
    ``rcut`` UNCAPPED, vectorized over frames. This is an O(N^2) reference search
    (correctness oracle); the O(N) ``vesin``/``ase`` backends arrive later behind a
    ``method`` key. Edges map every neighbor to its LOCAL owner
    (``src = mapping[neighbor]``), so the graph is ghost-free.

    When ``pair_excl`` is given, :func:`apply_pair_exclusion` is called as a
    post-process after the geometric search (the default path). A builder MAY
    natively fuse the exclusion into its search in a future PR; the contract is
    set-equality of valid-edge sets with the default post-process path.

    Parameters
    ----------
    coord
        (nf, nloc, 3) or (nf, nloc*3) local coordinates.
    atype
        (nf, nloc) local atom types; ``type < 0`` marks a virtual atom (excluded
        as both a center and a neighbor).
    box
        (nf, 3, 3) or (nf, 9) simulation cell; ``None`` for non-periodic.
    rcut
        Inclusive cutoff radius. Only the center's own extended index is
        excluded, so distinct atoms may have zero separation.
    layout
        edge-axis length policy; ``None`` => dynamic (torch) with ``min_edges`` guards.
    with_csr
        Whether to construct destination/source CSR views for a consumer that
        requires edge-grouped reductions.
    canonicalize
        Whether to reorder every edge field into destination-major form. Implies
        ``with_csr=True``.
    pair_excl
        Optional :class:`~deepmd.dpmodel.neighbor.graph.graph.PairExcludeMask`
        for model-level ``pair_exclude_types``. When given,
        :func:`apply_pair_exclusion` is applied after the geometric search. ``None``
        (default) leaves all geometrically valid edges present.
    compact
        Passed to :func:`apply_pair_exclusion`; see that function for details.
        Ignored when ``pair_excl`` is ``None``.
    """
    if layout is None:
        layout = GraphLayout()
    nf, nloc = atype.shape
    extended_coord, extended_atype, mapping, _ = _extend_coordinates(
        coord, atype, box, rcut
    )
    dst, neighbor, edge_vec = _dense_pairs(extended_coord, extended_atype, nloc, rcut)
    graph = _graph_from_extended_pairs(
        extended_coord, mapping, nloc, dst, neighbor, layout, edge_vec=edge_vec
    )
    graph = finalize_neighbor_graph(
        graph,
        nf * nloc,
        atype=atype,
        pair_excl=pair_excl,
        compact=compact,
        with_csr=with_csr,
        canonicalize=canonicalize,
        destination_sorted=True,
    )
    # The dense reference advertises canonical order only on explicit request.
    graph.destination_sorted = canonicalize
    return graph


def _dense_pairs(
    extended_coord: Array, extended_atype: Array, nloc: int, rcut: float
) -> tuple[Array, Array, Array]:
    """Identify physical pairs and retain the displacements used for screening."""
    xp = array_api_compat.array_namespace(extended_coord)
    nf = extended_atype.shape[0]
    nall = extended_atype.shape[1]
    # all center-neighbor displacements: (nf, nloc, nall, 3) = ext[j] - center[i]
    centers = extended_coord[:, :nloc, :]
    diff = extended_coord[:, None, :, :] - centers[:, :, None, :]
    dist = xp.linalg.vector_norm(diff, axis=-1)  # (nf, nloc, nall)
    # Only the first image contains each center's own extended index.
    dev = array_api_compat.device(extended_coord)
    index = xp.arange(nall, dtype=xp.int64, device=dev)
    keep = (
        (dist <= rcut)
        & (index[:nloc, None] != index[None, :])
        & (extended_atype[:, None, :] >= 0)
        & (extended_atype[:, :nloc, None] >= 0)
    )
    dst, neighbor = xp.nonzero(xp.reshape(keep, (nf * nloc, nall)))
    return dst, neighbor, xp_take_rows(xp.reshape(diff, (-1, 3)), dst * nall + neighbor)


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


def ranked_image_pairs(
    extended: Array,
    types: Array,
    nloc: int,
    rcut: float,
    limit: int,
    *,
    periodic: bool,
    method: str = "auto",
) -> tuple[Array, Array, Array | None]:
    """Select nearest images before mapping them to their local owners.

    Returns flat center IDs, frame-local image IDs and the selected vectors
    when the search has already computed them. Ties retain image order.
    """
    xp = array_api_compat.array_namespace(extended)
    nf = types.shape[0]
    vectors = None
    if method not in ("auto", "dense"):
        raise ValueError(f"Unsupported bounded graph search {method!r}.")
    if method == "auto" and _supports_cell_list(extended, nloc, periodic=periodic):
        dst, source, distance = _cell_candidates(extended, types, nloc, rcut)
        # Cell queries enumerate neighboring cells before image indices.
        # Restore the extended-index order for ties within each center.
        order = xp.argsort(source, stable=True)
        dst, source, distance = (
            xp_take_rows(v, order) for v in (dst, source, distance)
        )
    else:
        dst, source, vectors = _dense_pairs(extended, types, nloc, rcut)
        distance = xp.linalg.vector_norm(vectors, axis=-1)
    ids = nearest_neighbors(dst, distance, nf * nloc, limit)
    return (
        xp_take_rows(dst, ids),
        xp_take_rows(source, ids),
        xp_take_rows(vectors, ids) if vectors is not None else None,
    )


def build_bounded_graph(
    coord: Array,
    atype: Array,
    box: Array | None,
    rcut: float,
    limit: int,
    *,
    edge_dtype: Any,
    coord_dtype: Any | None = None,
    method: str = "auto",
    preserve_holes: bool = False,
    pair_excl: PairExcludeMask | None = None,
    with_csr: bool = False,
) -> NeighborGraph:
    """Select a mixed neighborhood in input precision before evaluating geometry.

    Centers retain their wrapped coordinates. Descriptors take differences
    after converting both endpoints to their working precision. When the
    precisions differ, the original displacement is retained for the virial.

    Parameters
    ----------
    coord, atype
        Local coordinates with shape (F, N, 3) or (F, 3 * N) and types with
        shape (F, N). Negative types mark virtual atoms.
    box
        Periodic cells with shape (F, 3, 3) or (F, 9), or None for free space.
    rcut
        Inclusive search radius.
    limit
        Maximum number of images per center before exclusions.
    edge_dtype
        Dtype for endpoint subtraction. None keeps the selected image
        positions for consumers using different precisions.
    coord_dtype
        Precision of the physical coordinates after selection. Defaults to
        the dtype of ``coord``.
    method
        ``"auto"`` follows the default dense or cell search, while ``"dense"``
        always uses the all-pairs search.
    preserve_holes
        Whether mixed rows count excluded positions in their slot numbers.
    pair_excl
        Pair exclusions applied after selection without backfilling.
    with_csr
        Whether to attach destination and source CSR views of the valid edges.
    """
    xp = array_api_compat.array_namespace(coord)
    nf, nloc = atype.shape
    extended, types, mapping, centers = _extend_coordinates(coord, atype, box, rcut)
    dst, source, vectors = ranked_image_pairs(
        extended, types, nloc, rcut, limit, periodic=box is not None, method=method
    )
    physical = sources = None
    if edge_dtype != coord.dtype or (
        coord_dtype is not None and coord.dtype != coord_dtype
    ):
        nall = types.shape[1]
        src_coord = xp_take_rows(
            xp.reshape(extended, (-1, 3)), (dst // nloc) * nall + source
        )
        dst_coord = xp_take_rows(xp.reshape(centers, (-1, 3)), dst)
        if edge_dtype is None:
            edge_dtype = coord.dtype if coord_dtype is None else coord_dtype
            sources = xp.astype(src_coord, edge_dtype, copy=False)
        vectors, physical = edge_displacements(
            src_coord, dst_coord, edge_dtype, coord_dtype
        )
    graph = _graph_from_extended_pairs(
        extended, mapping, nloc, dst, source, GraphLayout(min_edges=0), edge_vec=vectors
    )
    graph = finalize_neighbor_graph(
        graph,
        nf * nloc,
        atype=atype,
        pair_excl=pair_excl,
        compact=False,
        with_csr=with_csr,
        destination_sorted=True,
    )
    # Exclusions leave holes in the ranking. Only an attached CSR requires
    # the sorted flag to certify that active edges occupy a contiguous prefix.
    if not with_csr:
        graph.destination_sorted = True
    if coord_dtype is not None:
        centers = xp.astype(centers, coord_dtype, copy=False)
    graph.selection = NeighborSelection(
        limit, xp.reshape(centers, (nf * nloc, 3)), physical, preserve_holes, sources
    )
    return graph
