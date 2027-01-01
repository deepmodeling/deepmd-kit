# SPDX-License-Identifier: LGPL-3.0-or-later
"""Paired spin sites, periodic images and bounded neighbor selection."""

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
    xp_take_rows,
    xp_type_indices,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    NeighborSelection,
    node_ownership_mask,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
    edge_displacements,
    finalize_neighbor_graph,
    image_candidates,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    nearest_neighbors,
    neighbor_order,
)
from deepmd.dpmodel.neighbor.region import (
    image_shifts,
    inverse_cell,
    normalize_coord,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExclusions,
    )


def virtual_site_types(atype: Array, ntypes: int) -> Array:
    """Map each real type to its paired site type, preserving padding."""
    xp = array_api_compat.array_namespace(atype)
    atype = xp_type_indices(atype)
    return xp.where(atype >= 0, atype + ntypes, atype)


class SiteIndex(NamedTuple):
    """Bidirectional indices for paired sites on a flat physical atom axis."""

    real: Array
    virtual: Array
    owner: Array
    is_virtual: Array

    def pack(self, real: Array, virtual: Array) -> Array:
        """Gather two physical fields in frame-major site order."""
        xp = array_api_compat.array_namespace(real)
        rows = xp.where(self.is_virtual, self.owner + real.shape[0], self.owner)
        return xp_take_rows(xp.concat((real, virtual), axis=0), rows)

    def site_parameters(self, aparam: Array) -> Array:
        """Place the physical atom parameters on real sites only."""
        xp = array_api_compat.array_namespace(aparam)
        return xp.where(self.is_virtual[:, None], 0.0, xp_take_rows(aparam, self.owner))

    def physical_graph(self, sites: NeighborGraph) -> NeighborGraph:
        """Project site endpoints to physical owners without merging image edges."""
        selection = sites.selection
        assert selection is not None
        return NeighborGraph(
            n_node=sites.n_node // 2,
            n_local=sites.n_local // 2 if sites.n_local is not None else None,
            n_global=sites.n_global // 2 if sites.n_global is not None else None,
            edge_index=self.owner[sites.edge_index],
            edge_vec=sites.edge_vec,
            edge_mask=sites.edge_mask,
            selection=NeighborSelection(
                selection.limit,
                xp_take_rows(selection.centers, self.real),
                selection.displacements,
            ),
        )


def site_indices(n_node: Array, n_local: Array | None, count: int) -> SiteIndex:
    """Map physical rows and site rows without reading frame sizes on the host.

    Each frame stores its local atoms before its ghosts. Each of these
    blocks expands to all real sites followed by their virtual partners.
    A padding suffix beyond the per-frame counts forms a separate block.
    """
    xp = array_api_compat.array_namespace(n_node)
    device = array_api_compat.device(n_node)
    sizes = n_node
    if n_local is not None:
        sizes = xp.reshape(xp.stack((n_local, n_node - n_local), axis=1), (-1,))
    ends = xp.cumulative_sum(sizes, axis=0)
    atom = xp.arange(count, dtype=xp.int64, device=device)
    block = xp.searchsorted(ends, atom, side="right")
    bounds = xp.concat(
        (
            xp.zeros((1,), dtype=ends.dtype, device=device),
            ends,
            xp.full((1,), count, dtype=ends.dtype, device=device),
        ),
        axis=0,
    )
    start = xp_take_rows(bounds, block)
    width = xp_take_rows(bounds, block + 1) - start
    real = start + atom
    # Both halves of the site block have the same sequence of owners.
    # Site j belongs to the block of physical row floor(j / 2).
    site = xp.arange(2 * count, dtype=xp.int64, device=device)
    half = site // 2
    first = xp_take_rows(start, half)
    length = xp_take_rows(width, half)
    is_virtual = site >= 2 * first + length
    owner = site - first - xp.where(is_virtual, length, 0)
    return SiteIndex(real, real + width, owner, is_virtual)


class _SitePairs(NamedTuple):
    """Selected site IDs and source positions before and after displacement."""

    src: Array
    dst: Array
    origin: Array
    source: Array


def _periodic_images(
    coord: Array,
    offset: Array,
    box: Array,
    rcut: float,
) -> tuple[Array, Array]:
    """Wrap the owners and enumerate lattice translations in shell order."""
    xp = array_api_compat.array_namespace(coord)
    device = array_api_compat.device(coord)
    cells = xp.astype(xp.reshape(box, (-1, 3, 3)), coord.dtype, copy=False)
    inverse = inverse_cell(cells)
    coord = normalize_coord(coord, cells, inverse=inverse)

    # The real sites have zero offset. Include the full range of fractional
    # offsets of both real and virtual sites in the lattice search bounds.
    fractional = xp.astype(offset, coord.dtype, copy=False) @ inverse
    zero = xp.zeros((), dtype=coord.dtype, device=device)
    span = xp.maximum(xp.max(fractional, axis=1), zero) - xp.minimum(
        xp.min(fractional, axis=1), zero
    )
    extent = rcut * xp.linalg.vector_norm(inverse, axis=1) + span
    bounds = xp.astype(xp.ceil(xp.max(extent, axis=0)), xp.int64)
    shifts = image_shifts(bounds)
    return coord, xp.astype(shifts, cells.dtype) @ cells


def _select_sites(
    dst: Array,
    distance: Array,
    n_sites: int,
    limit: int,
    *,
    image: Array,
    width: int,
) -> Array:
    """Select periodic neighbors from candidates in image, site and atom order.

    Both central sites nominate physical images. The final ranking admits
    both sites of each nominated image. Only equal-distance groups can
    change order, since every first choice is still eligible.
    """
    if not dst.shape[0]:
        return dst
    xp = array_api_compat.array_namespace(distance)
    order, rank = neighbor_order(dst, distance, n_sites)
    chosen = xp.nonzero(rank < limit)[0]
    lengths = xp_take_rows(distance, order)
    tied = (rank[1:] != 0) & (lengths[1:] == lengths[:-1])
    if str(array_api_compat.device(distance)) == "cpu" and not xp.any(tied):
        return xp_take_rows(order, chosen)

    # The four site pairs for one physical image share a key. The flat
    # center ID distinguishes frames without a dense atom-pair matrix.
    atoms = width // 2
    center = dst // width * atoms + dst % atoms
    neighbor = image // width * atoms + image % atoms
    pair = neighbor * (n_sites // 2) + center
    selected = xp.sort(xp_take_rows(pair, xp_take_rows(order, chosen)))
    pos = xp.searchsorted(selected, pair)
    selected = xp.concat((selected, xp.full_like(pair[:1], -1)))
    eligible = xp_take_rows(selected, pos) == pair

    # Local sites stay first, followed by real and then virtual ghosts.
    # Keep the lattice order within each block and all other ranks intact.
    group = xp.cumulative_sum(xp.astype(~tied, xp.int64), axis=0, include_initial=True)
    priority = xp.astype((image >= width) & (image % width >= atoms), xp.int64)
    priority = xp.where(eligible, priority, 2)
    permutation = xp.argsort(3 * group + xp_take_rows(priority, order), stable=True)
    return xp_take_rows(order, xp_take_rows(permutation, chosen))


def _site_neighbors(
    coord: Array,
    offset: Array,
    sites: Array,
    types: Array,
    translations: Array | None,
    rcut: float,
    limit: int,
    method: str,
) -> _SitePairs:
    """Screen displaced sites in image-major order and fold only after selection."""
    xp = array_api_compat.array_namespace(coord)
    nf, width = types.shape
    nloc = width // 2
    if translations is not None:
        origins = coord[:, None, :, :] + translations[:, :, None, :]
        partners = origins + offset[:, None, :, :]
        sites = xp.reshape(xp.concat((origins, partners), axis=2), (nf, -1, 3))
        types = xp.tile(types, (1, translations.shape[1]))
    # Only the selected endpoints participate in differentiation.
    search = sites.detach() if array_api_compat.is_torch_array(sites) else sites
    dst, image, distance = image_candidates(
        search,
        types,
        search[:, :width, :],
        types[:, :width],
        rcut,
        periodic=translations is not None,
        method=method,
    )
    if translations is None:
        ids = nearest_neighbors(dst, distance, nf * width, limit)
    else:
        ids = _select_sites(dst, distance, nf * width, limit, image=image, width=width)
    dst, image = xp_take_rows(dst, ids), xp_take_rows(image, ids)
    frame = dst // width
    src = frame * width + image % width
    # The real site in the same image is the origin for fixed-spin strain.
    physical = image // width * width + image % nloc
    start = frame * sites.shape[1]
    flat = xp.reshape(sites, (-1, 3))
    return _SitePairs(
        src,
        dst,
        xp_take_rows(flat, start + physical),
        xp_take_rows(flat, start + image),
    )


def _candidate_neighbors(
    candidates: ImageEdges,
    atype: Array,
    offset: Array,
    sites: Array,
    index: SiteIndex,
    nframes: int,
    owned: Array,
    rcut: float,
    limit: int,
) -> _SitePairs:
    """Expand every supplied physical image before selecting site pairs."""
    xp = array_api_compat.array_namespace(atype)
    coord, dst, src, images, ranks = candidates
    n = atype.shape[0]
    real, virtual = index.real, index.virtual
    # Each center sees both sites of every physical neighbor, and its own
    # partner even in an isolated atom. A repeated owner in another image
    # contributes separately to both neighborhoods.
    keep = xp.nonzero(owned[dst] & (atype[src] >= 0))[0]
    src, dst, images = src[keep], dst[keep], images[keep]
    center = xp.nonzero(owned)[0]
    neighbor = xp.concat((real[src], virtual[src]))
    owner = xp.concat((dst, dst))
    src_site = xp.concat((neighbor, neighbor, virtual[center], real[center]))
    dst_site = xp.concat((real[owner], virtual[owner], real[center], virtual[center]))
    source = xp.concat((images, images + offset[src]))
    source = xp.concat((source, source, sites[virtual[center]], sites[real[center]]))
    distance = xp.linalg.vector_norm(source - sites[dst_site], axis=-1)

    inside = xp.nonzero(distance <= rcut)[0]
    if ranks is None or not n:
        order = inside[xp.argsort(src_site[inside], stable=True)]
        ids = order[nearest_neighbors(dst_site[order], distance[order], 2 * n, limit)]
    else:
        width = 2 * (n // nframes)
        local = xp.zeros(
            (2 * center.shape[0],),
            dtype=center.dtype,
            device=array_api_compat.device(center),
        )
        cells = xp.concat((xp.tile(ranks[keep], (4,)), local))
        image = cells * width + src_site % width
        order = inside[xp.argsort(image[inside], stable=True)]
        ids = order[
            _select_sites(
                dst_site[order],
                distance[order],
                2 * n,
                limit,
                image=image[order],
                width=width,
            )
        ]
    origins = xp.concat((images, images, images, images, coord[center], coord[center]))
    return _SitePairs(src_site[ids], dst_site[ids], origins[ids], source[ids])


def build_site_graph(
    coord: Array,
    atype: Array,
    offset: Array,
    ntypes: int,
    n_node: Array | None = None,
    n_local: Array | None = None,
    *,
    rcut: float,
    limit: int,
    pair_excl: PairExclusions | None,
    coord_dtype: Any,
    edge_dtype: Any | None,
    candidates: ImageEdges | None = None,
    mapping: Array | None = None,
    box: Array | None = None,
    method: str = "auto",
    with_csr: bool = False,
) -> tuple[NeighborGraph, Array]:
    """Expand physical atoms into paired sites before truncation and exclusions.

    Rectangular frames have types of shape (nf, nloc), with no explicit
    counts. A search enumerates periodic images of whole site pairs.
    With explicit counts the physical coordinates and offsets are flat,
    with shape (N, 3), and require an explicit candidate graph.
    External candidates enumerate physical images and omit each center's
    own unshifted image. A local owner map folds periodic images after
    ranking. Without a map, halo rows retain their physical site pairs.

    Returns the site graph and site types in local-then-ghost order.
    """
    xp = array_api_compat.array_namespace(coord)
    if n_node is None:
        nf, nloc = atype.shape
        n_node = xp.full(
            (nf,), nloc, dtype=xp.int64, device=array_api_compat.device(atype)
        )
        # Precomputed batches must wrap owners in the same precision as a
        # direct call, even when the scale table promotes the input spins.
        coord = xp.astype(coord, xp.result_type(coord, offset), copy=False)
        coord = xp.reshape(coord, (-1, 3))
        offset = xp.reshape(offset, (-1, 3))
        atype = xp.reshape(atype, (-1,))
    elif candidates is None:
        raise ValueError("Packed site counts require explicit physical candidates.")
    else:
        n_node = xp.astype(n_node, xp.int64, copy=False)
    if n_local is not None:
        n_local = xp.astype(n_local, xp.int64, copy=False)
    atype = xp_type_indices(atype)
    n = atype.shape[0]
    nf = n_node.shape[0]
    translations = None
    if candidates is None and box is not None and n:
        wrapped, translations = _periodic_images(
            xp.reshape(coord, (nf, nloc, 3)),
            xp.reshape(offset, (nf, nloc, 3)),
            box,
            rcut,
        )
        coord = xp.reshape(wrapped, (n, 3))
    index = site_indices(n_node, n_local, n)
    displaced = coord + offset
    sites = index.pack(xp.astype(coord, displaced.dtype, copy=False), displaced)
    types = index.pack(atype, virtual_site_types(atype, ntypes))
    if candidates is None:
        src, dst, origins, sources = _site_neighbors(
            xp.reshape(coord, (nf, nloc, 3)),
            xp.reshape(offset, (nf, nloc, 3)),
            xp.reshape(sites, (nf, 2 * nloc, 3)),
            xp.reshape(types, (nf, 2 * nloc)),
            translations,
            rcut,
            limit,
            method,
        )
    else:
        owned = atype >= 0
        if n_local is not None:
            owned = owned & node_ownership_mask(n_node, n_local, n)
        src, dst, origins, sources = _candidate_neighbors(
            candidates, atype, offset, sites, index, nf, owned, rcut, limit
        )
    # Only the physical origins translate under strain. The displacement
    # between unshifted partners vanishes exactly, including at large spin.
    physical = xp.astype(origins, coord_dtype, copy=False) - xp.astype(
        xp_take_rows(coord, xp_take_rows(index.owner, dst)), coord_dtype, copy=False
    )
    sites = xp.astype(sites, coord_dtype, copy=False)
    sources = xp.astype(sources, coord_dtype, copy=False)
    site_edges = xp.stack((src, dst))
    vectors, _ = edge_displacements(
        sources, xp_take_rows(sites, dst), edge_dtype or sites.dtype
    )
    if mapping is not None:
        if n_local is None:
            raise ValueError("A periodic owner map requires local atom counts.")
        # Select on the explicit image axis before folding. Ghost centers
        # contribute no rows, and a tied ghost follows every local site.
        local = node_ownership_mask(2 * n_node, 2 * n_local, 2 * n)
        sites, types = sites[local], types[local]
        owned_sites = site_indices(n_local, None, types.shape[0] // 2)
        owners = index.pack(owned_sites.real[mapping], owned_sites.virtual[mapping])
        site_edges = owners[site_edges]
        n_node, n_local = n_local, None
    graph = NeighborGraph(
        n_node=2 * n_node,
        n_local=None if n_local is None else 2 * n_local,
        edge_index=site_edges,
        edge_vec=vectors,
        edge_mask=xp.ones_like(src, dtype=xp.bool),
        destination_sorted=True,
        selection=NeighborSelection(
            limit,
            sites,
            physical,
            sources=sources if edge_dtype != sites.dtype else None,
        ),
    )
    # Exclusions keep their rank. Each descriptor assigns slots from the
    # masked, distance-ordered selection without admitting farther sites.
    graph = finalize_neighbor_graph(
        graph,
        types.shape[0],
        atype=types,
        pair_excl=pair_excl,
        compact=False,
        with_csr=with_csr,
        destination_sorted=True,
        presorted=True,
    )
    return graph, types


def site_selection(graph: NeighborGraph) -> NeighborSelection:
    """Use site displacements in place of the input's fixed-spin strain vectors.

    A separate copy of these vectors at the endpoint precision is needed
    only when the descriptor evaluates its cutoff at another precision.
    """
    selection = graph.selection
    assert selection is not None
    vectors = None
    if graph.edge_vec.dtype != selection.centers.dtype:
        if selection.sources is None:
            raise ValueError(
                "Mixed site precision requires the selected image coordinates."
            )
        vectors = selection.sources - selection.centers[graph.edge_index[1]]
    return replace(selection, displacements=vectors)
