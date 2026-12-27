# SPDX-License-Identifier: LGPL-3.0-or-later
"""Carry-all dense neighbor search and conversion of existing dense lists.

A search includes every neighbor within the cutoff. Converting a precomputed
list retains its original selection limit. Both operations use frame-major
node indices and map periodic images to their local owners.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    xp_take_first_n,
)

from .csr import (
    attach_edge_csr,
    masked_endpoint_csr,
)
from .graph import (
    GraphLayout,
    NeighborGraph,
    apply_pair_exclusion,
    pad_and_guard_edges,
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
    nall = extended_coord.shape[1]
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
        dst = xp.take(dst, keep, axis=0)
        neighbor = xp.take(neighbor, keep, axis=0)
    else:
        neighbor = xp.where(valid, neighbor, xp.zeros_like(neighbor))

    # Images occupy the suffix of each extended frame. Only the source
    # endpoint needs an owner lookup, while geometry uses the image itself.
    frame = dst // nloc
    g_nei = frame * nall + neighbor
    g_cen = dst + frame * (nall - nloc)
    src = frame * nloc + xp.take(xp.reshape(mapping, (-1,)), g_nei, axis=0)
    coord = xp.reshape(extended_coord, (nf * nall, 3))
    edge_vec = xp.take(coord, g_nei, axis=0) - xp.take(coord, g_cen, axis=0)
    if not compact:
        src = xp.where(valid, src, dst)
        edge_vec = xp.where(valid[:, None], edge_vec, xp.zeros_like(edge_vec))
    edge_index = xp.stack([src, dst], axis=0)
    edge_mask = valid
    if compact:
        edge_index, edge_vec, edge_mask = pad_and_guard_edges(
            edge_index, edge_vec, layout.edge_capacity, layout.edge_guards(nf * nloc)
        )
    graph = NeighborGraph(
        n_node=xp.full((nf,), nloc, dtype=xp.int64, device=dev),
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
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
    and derives the ghost-free flat local atom types ``(nf * nloc,)``. Shared by
    the dpa1 dense->graph forward adapter (``DescrptDPA1._call_graph_adapter``)
    and the input-stat graph path (``EnvMatStatSe._graph_env_mat``) so both build
    the graph identically.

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
        cutoff radius (neighbors kept where ``0 < |edge_vec| <= rcut``, matching the
        legacy nlist convention so this coincides with :func:`from_dense_quartet`
        at non-binding ``sel``).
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
    from deepmd.dpmodel.neighbor.nlist import (
        extend_coord_with_ghosts,
    )
    from deepmd.dpmodel.neighbor.region import (
        normalize_coord,
    )

    if layout is None:
        layout = GraphLayout()
    xp = array_api_compat.array_namespace(coord, atype)
    dev = array_api_compat.device(coord)
    nf, nloc = atype.shape[:2]
    coord = xp.reshape(coord, (nf, nloc, 3))
    if box is not None:
        box = xp.reshape(box, (nf, 3, 3))
        coord = normalize_coord(coord, box)
    extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
        coord, atype, box, rcut
    )
    extended_coord = xp.reshape(extended_coord, (nf, -1, 3))
    nall = extended_coord.shape[1]
    # all center-neighbor displacements: (nf, nloc, nall, 3) = ext[j] - center[i]
    centers = extended_coord[:, :nloc, :]
    diff = extended_coord[:, None, :, :] - centers[:, :, None, :]
    dist = xp.linalg.vector_norm(diff, axis=-1)  # (nf, nloc, nall)
    # per-slot (nf, nloc, nall) index grids
    ff_grid = xp.broadcast_to(
        xp.reshape(xp.arange(nf, dtype=xp.int64, device=dev), (nf, 1, 1)),
        (nf, nloc, nall),
    )
    i_grid = xp.broadcast_to(
        xp.reshape(xp.arange(nloc, dtype=xp.int64, device=dev), (1, nloc, 1)),
        (nf, nloc, nall),
    )
    j_grid = xp.broadcast_to(
        xp.reshape(xp.arange(nall, dtype=xp.int64, device=dev), (1, 1, nall)),
        (nf, nloc, nall),
    )
    # keep neighbors within rcut, dropping: the self extended atom (i==j; a periodic
    # IMAGE of i has j!=i and is kept), virtual neighbors, and virtual centers.
    not_self = j_grid != i_grid
    vir_nei = xp.broadcast_to((extended_atype < 0)[:, None, :], (nf, nloc, nall))
    vir_cen = xp.broadcast_to((atype < 0)[:, :, None], (nf, nloc, nall))
    keep_mask = (
        (dist <= rcut) & not_self & xp.logical_not(vir_nei) & xp.logical_not(vir_cen)
    )
    keep = xp.reshape(xp.nonzero(xp.reshape(keep_mask, (-1,)))[0], (-1,))
    ff_k = xp.take(xp.reshape(ff_grid, (-1,)), keep, axis=0)
    dst_local = xp.take(xp.reshape(i_grid, (-1,)), keep, axis=0)  # local center
    j_ext = xp.take(xp.reshape(j_grid, (-1,)), keep, axis=0)  # extended neighbor
    edge_vec = xp.take(xp.reshape(diff, (nf * nloc * nall, 3)), keep, axis=0)
    # cross-frame neighbor-owner gather via flat (frame * nall + idx)
    map_flat = xp.reshape(mapping, (nf * nall,))
    src_local = xp.take(map_flat, ff_k * nall + j_ext, axis=0)
    edge_index = xp.astype(
        xp.stack([ff_k * nloc + src_local, ff_k * nloc + dst_local], axis=0), xp.int64
    )
    edge_index, edge_vec, edge_mask = pad_and_guard_edges(
        edge_index, edge_vec, layout.edge_capacity, layout.edge_guards(nf * nloc)
    )
    n_node = xp.full((nf,), nloc, dtype=xp.int64, device=dev)
    graph = NeighborGraph(
        n_node=n_node,
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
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
