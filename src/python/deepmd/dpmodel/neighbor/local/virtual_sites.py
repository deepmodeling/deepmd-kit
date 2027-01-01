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

from deepmd.atomistic.cell import (
    cell_indices,
    image_translations,
    inverse_cell,
    normalize_coord,
)
from deepmd.dpmodel.neighbor.local.dense import (
    image_candidates,
    image_shifts,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    NeighborSelection,
    apply_pair_exclusion,
    edge_displacements,
    frame_id_from_n_node,
    node_ownership_mask,
)
from deepmd.dpmodel.neighbor.local.images import (
    batch_image_bounds,
    frame_image_bounds,
    image_mask,
)
from deepmd.dpmodel.neighbor.local.selection import (
    nearest_neighbors,
)
from deepmd.tensors.array_api import (
    xp_maximum_at,
    xp_stop_gradient,
    xp_take_rows,
    xp_type_indices,
)

if TYPE_CHECKING:
    from deepmd.atomistic.neighbors import (
        ImageEdges,
    )
    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.tensors.array_api import (
        Array,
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
    device = n_node.device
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
    variation: Array | None = None


def _site_variation(
    coord: Array,
    offset: Array,
    index: SiteIndex,
    src: Array,
    dst: Array,
    translation: Array | None,
) -> Array:
    """Keep the variation of site displacements at fixed image identity.

    Translation of an atom moves both sites together. Cancel the common
    position before accumulating gradients because opposite forces at
    coincident partners can dwarf the entire physical response.
    """
    xp = array_api_compat.array_namespace(coord)
    first, second = index.owner[src], index.owner[dst]
    positions = xp.reshape(coord, (-1, 3))
    motion = xp.where(
        (first != second)[:, None], positions[first] - positions[second], 0.0
    )
    if translation is not None:
        motion = motion + translation
    shifts = xp.reshape(offset, (-1, 3))
    delta = xp.where(index.is_virtual[:, None], shifts[index.owner], 0.0)
    motion = motion + delta[src] - delta[dst]
    return motion - xp_stop_gradient(motion)


def _site_bounds(
    cells: Array,
    offset: Array,
    rcut: float,
    frame: Array | None,
) -> Array:
    """Bound parent shifts by the fractional span of real and virtual sites."""
    xp = array_api_compat.array_namespace(offset)
    # The zero displacements of the real sites participate in both extrema.
    inverse = inverse_cell(xp.astype(cells, xp.float64, copy=False))
    offset = xp.astype(offset, xp.float64, copy=False)
    zero = xp.zeros_like(inverse[:, 0, :])
    if frame is None:
        fractional = offset @ inverse
        span = xp.maximum(xp.max(fractional, axis=1), zero) - xp.minimum(
            xp.min(fractional, axis=1), zero
        )
    else:
        fractional = (offset[:, None, :] @ xp_take_rows(inverse, frame))[:, 0, :]
        span = xp_maximum_at(zero, frame, fractional) + xp_maximum_at(
            xp.zeros_like(zero), frame, -fractional
        )
    return frame_image_bounds(cells, rcut, fractional_span=span)


def _site_neighbors(
    coord: Array,
    offset: Array,
    sites: Array,
    types: Array,
    translations: Array | None,
    within: Array | None,
    index: SiteIndex,
    rcut: float,
    limit: int,
    allow_bins: bool,
) -> _SitePairs:
    """Screen displaced sites in image-major order and fold only after selection."""
    xp = array_api_compat.array_namespace(coord)
    nf, width = types.shape
    nloc = width // 2
    # Search in (image, owner, real or virtual) order. The model stores
    # all real sites before the virtual ones, so keep a map from search
    # indices to the corresponding rows of each frame.
    rows = xp.arange(nf * width, dtype=xp.int64, device=coord.device)
    rows = xp.reshape(xp.matrix_transpose(xp.reshape(rows, (nf, 2, nloc))), (-1,))
    types = xp.reshape(xp_take_rows(xp.reshape(types, (-1,)), rows), (nf, width))
    if translations is None:
        sites = xp.reshape(
            xp_take_rows(xp.reshape(sites, (-1, 3)), rows), (nf, width, 3)
        )
    else:
        origins = coord[:, None, :, :] + translations[:, :, None, :]
        partners = origins + offset[:, None, :, :]
        sites = xp.reshape(xp.stack((origins, partners), axis=-2), (nf, -1, 3))
        assert within is not None
        types = xp.reshape(
            xp.where(within[:, :, None], types[:, None, :], -1), (nf, -1)
        )
    # Only the selected endpoints participate in differentiation.
    points = xp_stop_gradient(sites)
    dst, image, distance = image_candidates(
        points,
        types,
        points[:, :width, :],
        types[:, :width],
        rcut,
        periodic=translations is not None,
        allow_bins=allow_bins,
    )
    dst = xp_take_rows(rows, dst)
    ids = nearest_neighbors(dst, distance, nf * width, limit)
    dst, image = xp_take_rows(dst, ids), xp_take_rows(image, ids)
    frame = dst // width
    src = xp_take_rows(rows, frame * width + image % width)
    # Fixed-spin strain acts on the real site of each adjacent pair.
    physical = image - image % 2
    start = frame * sites.shape[1]
    flat = xp.reshape(sites, (-1, 3))
    variation = None
    if array_api_compat.is_torch_array(sites) and sites.requires_grad:
        shift = None if translations is None else translations[frame, image // width]
        variation = _site_variation(coord, offset, index, src, dst, shift)
    return _SitePairs(
        src,
        dst,
        xp_take_rows(flat, start + physical),
        xp_take_rows(flat, start + image),
        variation,
    )


def _candidate_neighbors(
    candidates: ImageEdges,
    atype: Array,
    offset: Array,
    sites: Array,
    index: SiteIndex,
    owned: Array,
    n_node: Array,
    box: Array | None,
    mapping: Array | None,
    bounds: Array | None,
    rcut: float,
    limit: int,
) -> _SitePairs:
    """Expand every supplied physical image before selecting site pairs."""
    xp = array_api_compat.array_namespace(atype)
    coord, dst, src = candidates.centers, candidates.dst, candidates.src
    images = candidates.images
    n = atype.shape[0]
    real, virtual = index.real, index.virtual
    # Each center sees both sites of every physical neighbor, and its own
    # partner even in an isolated atom. A repeated owner in another image
    # contributes separately to both neighborhoods.
    valid = owned[dst] & (atype[src] >= 0)
    if candidates.image_shifts is not None:
        valid &= (src != dst) | xp.any(candidates.image_shifts != 0, axis=-1)
    shifts = candidates.image_shifts
    if box is not None and bounds is not None:
        frame = xp.searchsorted(xp.cumulative_sum(n_node), dst, side="right")
        if shifts is None:
            cells = xp.astype(xp.reshape(box, (-1, 3, 3)), xp.float64, copy=False)
            endpoints = xp.stack((images, coord[dst]), axis=1)
            lattice = cell_indices(
                xp.astype(endpoints, xp.float64, copy=False), xp_take_rows(cells, frame)
            )
            shifts = xp.astype(lattice[:, 0] - lattice[:, 1], xp.int64)
        valid &= xp.all(xp.abs(shifts) <= xp_take_rows(bounds, frame), axis=-1)
    keep = xp.nonzero(valid)[0]
    src, dst, images = src[keep], dst[keep], images[keep]
    center = xp.nonzero(owned)[0]
    # A stable sort by owner keeps its real site before its virtual one.
    # Keep the full integer range for externally supplied atom IDs.
    parent = xp.concat((src, src, center))
    targets = xp.concat((real[dst], virtual[dst]))
    src_site = xp.concat((real[parent], virtual[parent]))
    dst_site = xp.concat((targets, virtual[center], targets, real[center]))
    origin = xp.concat((images, images, coord[center]))
    source = xp.concat((origin, origin + offset[parent]))
    distance = xp.linalg.vector_norm(source - sites[dst_site], axis=-1)

    inside = xp.nonzero(distance <= rcut)[0]
    # Each retained pair needs a Cartesian vector. Bound this compact axis
    # independently of the sum of the expanded candidate capacities.
    if not isinstance(inside.shape[0], int) and array_api_compat.is_torch_array(inside):
        import torch

        torch._constrain_as_size(
            inside.shape[0], min=0, max=torch.iinfo(torch.int64).max // 3
        )
    if shifts is not None:
        shifts = shifts[keep]
        # Without image shifts the local-then-ghost ordering itself
        # distinguishes the primary cell from images of an earlier owner.
        if mapping is not None:
            parent = mapping[parent]
        local = xp.zeros(
            (center.shape[0], 3),
            dtype=shifts.dtype,
            device=center.device,
        )
        shifts = xp.tile(xp.concat((shifts, shifts, local)), (2, 1))[inside]
    if candidates.stable_ids is not None:
        parent = candidates.stable_ids[parent]
    priority = xp.concat((parent, parent))
    order = nearest_neighbors(
        dst_site[inside],
        distance[inside],
        2 * n,
        limit,
        owners=priority[inside],
        shifts=shifts,
    )
    ids = inside[order]
    variation = None
    if array_api_compat.is_torch_array(sites) and sites.requires_grad:
        translation = None
        if box is not None:
            cells = xp.reshape(box, (-1, 3, 3))
            frame = xp.searchsorted(
                xp.cumulative_sum(2 * n_node), dst_site[ids], side="right"
            )
            translation = image_translations(shifts[order], cells[frame])
        variation = _site_variation(
            coord, offset, index, src_site[ids], dst_site[ids], translation
        )
    origins = xp.concat((origin, origin))
    return _SitePairs(
        src_site[ids], dst_site[ids], origins[ids], source[ids], variation
    )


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
    allow_bins: bool = True,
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
    rectangular = n_node is None
    if n_node is None:
        nf, nloc = atype.shape
        n_node = xp.full((nf,), nloc, dtype=xp.int64, device=atype.device)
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
    if mapping is not None:
        mapping = xp.astype(mapping, xp.int64, copy=False)
    atype = xp_type_indices(atype)
    n = atype.shape[0]
    nf = n_node.shape[0]
    translations = within = bounds = None
    if box is not None and n:
        cells = xp.astype(xp.reshape(box, (-1, 3, 3)), coord.dtype, copy=False)
        shifts = xp.where((atype >= 0)[:, None], offset, xp.zeros_like(offset))
        frame = None
        if rectangular:
            shifts = xp.reshape(shifts, (nf, nloc, 3))
        else:
            frame = frame_id_from_n_node(n_node, n_total=n)
        bounds = _site_bounds(cells, shifts, rcut, frame)
        if candidates is None:
            wrapped = normalize_coord(xp.reshape(coord, (nf, nloc, 3)), cells)
            coord = xp.reshape(wrapped, (n, 3))
            images = image_shifts(batch_image_bounds(bounds))
            within = image_mask(images, bounds)
            translations = image_translations(images, cells[:, None, :, :])
    index = site_indices(n_node, n_local, n)
    displaced = coord + offset
    sites = index.pack(xp.astype(coord, displaced.dtype, copy=False), displaced)
    types = index.pack(atype, virtual_site_types(atype, ntypes))
    if candidates is None:
        pairs = _site_neighbors(
            xp.reshape(coord, (nf, nloc, 3)),
            xp.reshape(offset, (nf, nloc, 3)),
            xp.reshape(sites, (nf, 2 * nloc, 3)),
            xp.reshape(types, (nf, 2 * nloc)),
            translations,
            within,
            index,
            rcut,
            limit,
            allow_bins,
        )
    else:
        owned = atype >= 0
        if n_local is not None:
            owned = owned & node_ownership_mask(n_node, n_local, n)
        pairs = _candidate_neighbors(
            candidates,
            atype,
            offset,
            sites,
            index,
            owned,
            n_node,
            box,
            mapping,
            bounds,
            rcut,
            limit,
        )
    src, dst, origins, sources, variation = pairs
    if variation is not None:
        # Keep both rounded endpoint values. The selected source carries
        # the variation of their difference, also for mixed-precision views.
        sites = xp_stop_gradient(sites)
        sources = xp_stop_gradient(sources) + variation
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
    graph = apply_pair_exclusion(graph, types, pair_excl)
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
