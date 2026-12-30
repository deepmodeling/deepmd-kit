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
    NamedTuple,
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
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.neighbor.nlist import (
    format_nlist,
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
    ordered_edge_view,
    ordered_type_mask,
)

if TYPE_CHECKING:
    from ase.neighborlist import (
        NewPrimitiveNeighborList,
    )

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


def _mapped_images(
    mapping: Array,
    nloc: int,
    dst: Array,
    neighbor: Array,
    valid: Array | None,
) -> tuple[Array, Array, Array | None]:
    """Return flat image and owner indices and the validity of supplied slots.

    Internal searches supply valid images. For external slots the local
    owner must be checked before adding the frame offset, since an unmapped
    image would otherwise refer to an atom of an adjacent frame.
    """
    xp = array_api_compat.array_namespace(mapping)
    frame = dst // nloc
    image = frame * mapping.shape[1] + neighbor
    owner = xp_take_rows(xp.reshape(mapping, (-1,)), image)
    if valid is not None:
        local = (owner >= 0) & (owner < nloc)
        owner = xp.where(local, owner, 0)
        valid = valid & local
    return image, frame * nloc + owner, valid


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
    compact: bool = False,
) -> NeighborGraph:
    """Map flat centers and frame-local image indices to local nodes and geometry.

    Dense searches supply the displacements used for filtering. Other inputs
    gather geometry from the original images. A supplied mask identifies
    candidate slots to validate before compaction or shape-static conversion.
    """
    xp = array_api_compat.array_namespace(extended_coord, mapping)
    dev = array_api_compat.device(extended_coord)
    nf, nall = extended_coord.shape[:2]
    g_nei, src, edge_mask = _mapped_images(mapping, nloc, dst, neighbor, edge_mask)
    if compact and edge_mask is not None:
        keep = xp.nonzero(edge_mask)[0]
        src, dst, g_nei = (xp_take_rows(v, keep) for v in (src, dst, g_nei))
        edge_mask = None
    if edge_vec is None:
        g_cen = dst + (dst // nloc) * (nall - nloc)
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
    """Convert a dense neighbor list to a graph over its local atoms.

    The list already determines neighbor selection, including any truncation
    by ``sel``. Each valid slot contributes an edge from ``mapping[neighbor]``
    to its local center. The displacement uses the image coordinate,
    ``extended_coord[neighbor] - extended_coord[center]``, which includes the
    periodic shift. Node indices have a ``frame * nloc`` offset, so forces on
    images of the same atom accumulate at its local owner within that frame.

    Parameters
    ----------
    extended_coord
        (nf, nall, 3) extended (local + ghost) coordinates.
    nlist
        (nf, nloc, nsel) neighbor list into the extended atoms; -1 is padding.
    mapping
        (nf, nall) extended -> local-owner index (local atoms map to themselves).
    layout
        Edge-axis length policy for compact output. The default appends
        ``min_edges`` masked guards.
    compact
        If True (default), select real edges with ``nonzero`` and apply
        :func:`pad_and_guard_edges`. For a static shape during export, set
        this to False to keep one edge per slot (``E = nf * nloc * nsel``).
        A missing slot or an image without a local owner has a false mask,
        a zero displacement and the center as its source.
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
    valid = (neighbor >= 0) & (neighbor < extended_coord.shape[1])
    neighbor = xp.where(valid, neighbor, xp.zeros_like(neighbor))

    graph = _graph_from_extended_pairs(
        extended_coord,
        mapping,
        nloc,
        dst,
        neighbor,
        layout,
        edge_mask=valid,
        compact=compact,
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
    n_sources: int | None = None,
) -> NeighborGraph:
    """Build every directed image pair inside the cutoff by an all-pairs search.

    Each edge retains its image displacement and points to the local owner.
    The geometric selection is independent of descriptor quotas.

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
        Edge-axis length policy before pair exclusions. The default appends
        masked guards when the graph has at least one node.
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
    n_sources
        Number of leading atom columns in each frame. Trailing query points
        act only as centers. By default every column is an atom.
    """
    if layout is None:
        layout = GraphLayout()
    nf, nloc = atype.shape
    extended_coord, mapping, _, dst, neighbor, edge_vec = _search_images(
        coord, atype, box, rcut, n_sources
    )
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


def _search_images(
    coord: Array,
    atype: Array,
    box: Array | None,
    rcut: float,
    n_sources: int | None,
    *,
    limit: int | None = None,
    method: str = "dense",
) -> tuple[Array, Array, Array, Array, Array, Array | None]:
    """Return the image table, owners, centers and selected image pairs.

    A frame with query points has more centers than physical sources. Only
    atoms generate images, so the search space grows linearly with the
    number of queries and no query can consume another center's quota.
    """
    xp = array_api_compat.array_namespace(coord)
    nf, nloc = atype.shape
    if method not in ("auto", "dense"):
        raise ValueError(f"Unsupported graph search {method!r}.")
    extended, types, mapping, centers = _extend_coordinates(
        coord, atype, box, rcut, n_sources=n_sources
    )
    if n_sources is None and limit is not None:
        dst, source, distance, vectors = image_candidates(
            extended, types, nloc, rcut, periodic=box is not None, method=method
        )
    else:
        dst, source, vectors = _dense_pairs(
            extended, types, centers, atype, rcut, n_sources
        )
        if limit is not None:
            distance = xp.linalg.vector_norm(vectors, axis=-1)
    if limit is not None:
        ids = nearest_neighbors(dst, distance, nf * nloc, limit)
        dst, source = xp_take_rows(dst, ids), xp_take_rows(source, ids)
        if vectors is not None:
            vectors = xp_take_rows(vectors, ids)
    return extended, mapping, centers, dst, source, vectors


def _dense_pairs(
    extended_coord: Array,
    extended_atype: Array,
    centers: Array,
    center_types: Array,
    rcut: float,
    n_sources: int | None = None,
) -> tuple[Array, Array, Array]:
    """Identify physical pairs and retain the displacements used for screening."""
    xp = array_api_compat.array_namespace(extended_coord)
    nf, nloc = center_types.shape
    nall = extended_atype.shape[1]
    diff = extended_coord[:, None, :, :] - centers[:, :, None, :]
    dist = xp.linalg.vector_norm(diff, axis=-1)
    # A query can share an index with a periodic image in the shorter source
    # table. Only an atom and its own unshifted copy form a self pair.
    dev = array_api_compat.device(extended_coord)
    image = xp.arange(nall, dtype=xp.int64, device=dev)
    if n_sources is None:
        distinct = image[:nloc, None] != image[None, :]
    else:
        center = xp.arange(nloc, dtype=xp.int64, device=dev)
        distinct = (center[:, None] >= n_sources) | (center[:, None] != image[None, :])
    keep = (
        (dist <= rcut)
        & distinct
        & (extended_atype[:, None, :] >= 0)
        & (center_types[:, :, None] >= 0)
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


def image_candidates(
    extended: Array,
    types: Array,
    nloc: int,
    rcut: float,
    *,
    periodic: bool,
    method: str = "auto",
) -> tuple[Array, Array, Array, Array | None]:
    """Return centers, image IDs, distances and any computed displacements.

    Each center's candidates follow extended image order. A stable distance
    ranking can therefore resolve ties without sorting the endpoints again.
    """
    xp = array_api_compat.array_namespace(extended)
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
        dst, source, vectors = _dense_pairs(
            extended, types, extended[:, :nloc, :], types[:, :nloc], rcut
        )
        distance = xp.linalg.vector_norm(vectors, axis=-1)
    return dst, source, distance, vectors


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
    n_sources: int | None = None,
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
    n_sources
        Number of leading atom columns in each frame. Trailing query points
        act only as centers. By default every column is an atom.
    """
    xp = array_api_compat.array_namespace(coord)
    nf, nloc = atype.shape
    extended, mapping, centers, dst, source, vectors = _search_images(
        coord, atype, box, rcut, n_sources, limit=limit, method=method
    )
    physical = sources = None
    if (
        edge_dtype is None
        or edge_dtype != coord.dtype
        or (coord_dtype is not None and coord.dtype != coord_dtype)
    ):
        nall = extended.shape[1]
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


class ImageEdges(NamedTuple):
    """Physical image pairs with flat center and owner indices.

    Centers index the node axis with shape (N, 3). Each source retains its
    image coordinate even when several images have the same owner.
    """

    centers: Array
    dst: Array
    src: Array
    images: Array
    image_rank: Array | None = None
    """Rank of each physical image for site expansion, with zero for local atoms."""


def ranked_image_graph(
    edges: ImageEdges,
    atype: Array,
    rcut: float,
    sel: list[int],
    *,
    pair_excl: PairExcludeMask | None,
    edge_dtype: Any,
    coord_dtype: Any,
    sort_neighbors: bool,
    mixed_types: bool,
    occupied: Array | None = None,
    distance: Array | None = None,
) -> NeighborGraph:
    """Bind selected images at the precisions of the descriptor and its input.

    Providers with separate species budgets assign them before the final
    distance check. A hole has a safe lookup index but does not consume a
    species quota. Pair exclusions do not admit replacement neighbors.
    """
    xp = array_api_compat.array_namespace(atype)
    nf, nloc = atype.shape
    centers, dst, src, source, _ = edges
    sources = xp.astype(source, coord_dtype, copy=False) if edge_dtype is None else None
    vectors, physical = edge_displacements(
        source, xp_take_rows(centers, dst), edge_dtype or coord_dtype, coord_dtype
    )
    if distance is not None and not mixed_types:
        occupied = xp.isfinite(distance)
    graph = NeighborGraph(
        n_node=xp.full(
            (nf,), nloc, dtype=xp.int64, device=array_api_compat.device(atype)
        ),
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
        ),
    )
    types = xp.reshape(atype, (-1,))
    if occupied is not None and not mixed_types:
        graph.edge_mask = ordered_type_mask(graph, types, sel)
    if distance is not None:
        graph.edge_mask &= distance <= rcut
    filtered = apply_pair_exclusion(graph, types, pair_excl)
    if sort_neighbors and (distance is not None or filtered is not graph):
        keep = xp.nonzero(filtered.edge_mask)[0]
        if distance is not None:
            order = nearest_neighbors(
                xp_take_rows(dst, keep),
                xp_take_rows(distance, keep),
                nf * nloc,
                sum(sel),
            )
            keep = xp_take_rows(keep, order)
        filtered = ordered_edge_view(filtered, keep)
    return filtered


def build_external_graph(
    strategy: NeighborList | NewPrimitiveNeighborList | ImageEdges,
    coord: Array,
    atype: Array,
    box: Array | None,
    rcut: float,
    sel: list[int],
    *,
    pair_excl: PairExcludeMask | None,
    edge_dtype: Any,
    coord_dtype: Any,
    sort_neighbors: bool,
    mixed_types: bool = True,
) -> NeighborGraph:
    """Build a bounded graph from image pairs or an external candidate list.

    ASE supplies selected image pairs. Extended-coordinate providers supply
    candidate rows and apply model exclusions during their search.
    """
    xp = array_api_compat.array_namespace(coord, atype)
    distance = occupied = None
    if not isinstance(strategy, (NeighborList, ImageEdges)):
        from .ase_builder import (
            ase_image_edges,
        )

        strategy = ase_image_edges(strategy, coord, atype, box, rcut, limit=sum(sel))
    if isinstance(strategy, ImageEdges):
        edges = strategy
        # Rounding in the model's distance calculation can change ties and
        # cutoff membership after the original search selected the images.
        distance = xp.linalg.vector_norm(
            edges.images - xp_take_rows(edges.centers, edges.dst), axis=-1
        )
    else:
        nf, nloc = atype.shape
        positions, _, rows, owners = strategy.build(
            xp.reshape(coord, (nf, nloc, 3)), atype, box, rcut, sel, pair_excl=pair_excl
        )
        pair_excl = None
        sort_neighbors = sort_neighbors or rows.shape[-1] > sum(sel)
        edges, occupied = _candidate_images(
            positions, rows, owners, rcut, sum(sel), sort_neighbors
        )
    return ranked_image_graph(
        edges,
        atype,
        rcut,
        sel,
        pair_excl=pair_excl,
        edge_dtype=edge_dtype,
        coord_dtype=coord_dtype,
        sort_neighbors=sort_neighbors,
        occupied=occupied,
        distance=distance,
        mixed_types=mixed_types,
    )


def _candidate_images(
    positions: Array,
    rows: Array,
    owners: Array,
    rcut: float,
    limit: int,
    sort_neighbors: bool,
) -> tuple[ImageEdges, Array]:
    """Apply the cutoff and mixed cap before species quotas.

    A short, ordered row retains its interior holes. Oversized rows require
    a distance sort. The image index supplies the physical position and
    its mapped owner identifies the source node.
    """
    xp = array_api_compat.array_namespace(positions)
    nf, nloc, width = rows.shape
    nall = owners.shape[1]
    positions = xp.reshape(positions, (nf, nall, 3))
    centers = xp.reshape(positions[:, :nloc, :], (-1, 3))
    width = min(width, limit)
    rows = format_nlist(positions, rows, width, rcut, extra_nlist_sort=sort_neighbors)
    rows = xp.reshape(rows, (nf * nloc, width))
    valid = rows >= 0
    if not sort_neighbors and width:
        columns = xp.arange(width, dtype=xp.int64, device=array_api_compat.device(rows))
        stop = xp.max(xp.where(valid, columns + 1, 0), axis=1)
        valid = columns < stop[:, None]
    dst, slot = xp.nonzero(valid)
    image = xp_take_rows(xp.reshape(rows, (-1,)), dst * width + slot)
    lookup, src, occupied = _mapped_images(
        owners, nloc, dst, xp.clip(image, min=0), image >= 0
    )
    source = xp_take_rows(xp.reshape(positions, (-1, 3)), lookup)
    return ImageEdges(centers, dst, src, source), occupied
