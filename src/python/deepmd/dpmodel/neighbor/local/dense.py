# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reference geometry on ordered image tables and preassigned slots."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat

from deepmd.atomistic.cell import (
    image_translations,
    normalize_coord,
)
from deepmd.atomistic.neighbors import (
    ImageEdges,
)
from deepmd.dpmodel.neighbor.local import (
    bins,
)
from deepmd.dpmodel.neighbor.local.graph import (
    GraphLayout,
    NeighborGraph,
    pad_and_guard_edges,
)
from deepmd.dpmodel.neighbor.local.images import (
    batch_image_bounds,
    frame_image_bounds,
    image_mask,
    image_order,
)
from deepmd.dpmodel.neighbor.local.selection import (
    nearest_neighbors,
    ranked_image_graph,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_take_first_n,
    xp_take_rows,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )


def image_shifts(bounds: Array) -> Array:
    """Enumerate integer translations in shell order with lexicographic ties."""
    xp = array_api_compat.array_namespace(bounds)
    device = bounds.device
    # The portable stable sort uses signed 32-bit offsets for one segment.
    # Preserve invalid reaches as invalid widths even if doubling overflows.
    limit = 2**31 - 1
    lengths = 2 * xp.clip(bounds, min=-1, max=limit // 2 + 1) + 1
    message = "Periodic image table exceeds the signed 32-bit sort range"
    if array_api_compat.is_torch_array(bounds):
        import torch

        # Division bounds the product without overflowing it. Keep the
        # capacity check in the traced graph, before allocation. A symbolic
        # shape hint alone need not survive a second export of that graph.
        widths = lengths.tolist()
        for width in widths:
            torch._check(width >= 1, lambda: message)
            torch.ops.aten._assert_scalar.default(width <= limit, message)
            limit //= width
    else:
        widths = to_numpy_array(lengths).tolist()
        if min(widths) < 1 or widths[0] * widths[1] * widths[2] > limit:
            raise ValueError(message)
    axes = [xp.arange(w, dtype=xp.int64, device=device) - w // 2 for w in widths]
    shifts = xp.reshape(xp.stack(xp.meshgrid(*axes, indexing="ij"), axis=-1), (-1, 3))
    return xp_take_rows(shifts, image_order(shifts))


def extend_coord_with_ghosts(
    coord: Array,
    atype: Array,
    cell: Array | None,
    rcut: float,
    nbuff: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Append periodic images and map them to their local owners.

    Parameters
    ----------
    coord
        Local coordinates with shape (nf, nloc, 3) or (nf, 3 * nloc).
    atype
        Local types with shape (nf, nloc).
    cell
        Cells with shape (nf, 3, 3) or (nf, 9). None retains only local atoms.
    rcut
        Cutoff radius in Å.
    nbuff
        Optional integer image bounds with shape (3,) shared by all frames.
        The default covers the cutoff for every cell.

    Returns
    -------
    extended_coord
        Coordinates with shape (nf, 3 * nall) in lattice shell order.
    extended_atype
        Types with shape (nf, nall).
    index_mapping
        Local owner indices with shape (nf, nall).
    """
    xp = array_api_compat.array_namespace(coord, atype)
    nf, nloc = atype.shape
    # int64 for index
    aidx = xp.tile(
        xp.arange(nloc, dtype=xp.int64, device=atype.device)[xp.newaxis, :],
        (nf, 1),
    )
    if cell is None:
        nall = nloc
        extend_coord = coord
        extend_atype = atype
        extend_aidx = aidx
    else:
        coord = xp.reshape(coord, (nf, nloc, 3))
        cell = xp.reshape(cell, (nf, 3, 3))
        bounds = None
        if nbuff is None:
            bounds = frame_image_bounds(cell, rcut)
            nbuff = batch_image_bounds(bounds)
        shift_idx = image_shifts(nbuff)
        ns, _ = shift_idx.shape
        nall = ns * nloc
        shift_vec = image_translations(shift_idx, cell[:, None, :, :])
        extend_coord = coord[:, None, :, :] + shift_vec[:, :, None, :]
        # A shared image table can extend past a frame's physical shell.
        # Subtraction at a face may round such a displacement onto the cutoff.
        if bounds is None:
            extend_atype = xp.tile(atype[:, None, :], (1, ns, 1))
        else:
            within = image_mask(shift_idx, bounds)
            extend_atype = xp.where(within[..., None], atype[:, None, :], -1)
        extend_aidx = xp.tile(aidx[:, :, xp.newaxis], (1, ns, 1))

    return (
        xp.reshape(extend_coord, (nf, nall * 3)),
        xp.reshape(extend_atype, (nf, nall)),
        xp.reshape(extend_aidx, (nf, nall)),
    )


def extend_coordinates(
    coord: Array,
    atype: Array,
    box: Array | None,
    rcut: float,
    *,
    n_sources: int | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Wrap all centers, then append periodic images of the atom columns.

    If ``n_sources`` is given, trailing columns hold queries. They share the
    atoms' wrapping convention but never appear in the image table.
    """
    xp = array_api_compat.array_namespace(coord, atype)
    nframes, nloc = atype.shape
    coord = xp.reshape(coord, (nframes, nloc, 3))
    if box is not None:
        box = xp.reshape(box, (nframes, 3, 3))
        coord = normalize_coord(coord, box)
    if n_sources is not None and not 0 <= n_sources <= nloc:
        raise ValueError(f"Expected 0 to {nloc} source columns, got {n_sources}.")
    extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
        coord[:, :n_sources, :], atype[:, :n_sources], box, rcut
    )
    extended_coord = xp.reshape(extended_coord, (nframes, extended_atype.shape[1], 3))
    return extended_coord, extended_atype, mapping, coord


def dense_pair_geometry(
    extended_coord: Array,
    extended_atype: Array,
    centers: Array,
    center_types: Array,
    rcut: float,
    n_sources: int | None = None,
) -> tuple[Array, Array, Array]:
    """Return displacements, distances and the geometric candidate mask.

    The same image can occur in a graph or a bounded row. Mask negative
    types explicitly because moving a placeholder by a finite distance
    can round to the original coordinate at large translations.
    """
    xp = array_api_compat.array_namespace(extended_coord)
    nloc = center_types.shape[1]
    nall = extended_atype.shape[1]
    diff = extended_coord[:, None, :, :] - centers[:, :, None, :]
    dist = xp.linalg.vector_norm(diff, axis=-1)
    # A query can share an index with a periodic image in the shorter source
    # table. Only an atom and its own unshifted copy form a self pair.
    dev = extended_coord.device
    image = xp.arange(nall, dtype=xp.int64, device=dev)
    center = xp.arange(nloc, dtype=xp.int64, device=dev)
    distinct = center[:, None] != image[None, :]
    if n_sources is not None:
        distinct = distinct | (center[:, None] >= n_sources)
    keep = (
        (dist <= rcut)
        & distinct
        & (extended_atype[:, None, :] >= 0)
        & (center_types[:, :, None] >= 0)
    )
    return diff, dist, keep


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
    dev = extended_coord.device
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

    Returns
    -------
    graph
        The :class:`NeighborGraph` over the local atoms (``n_node = nloc`` per
        frame): ``edge_index`` ``[src, dst]`` in local indices, ``edge_vec`` the
        neighbor-minus-center displacement, and ``edge_mask`` flagging real edges.
    """
    if layout is None:
        layout = GraphLayout()
    if not compact and layout.edge_capacity is not None:
        raise NotImplementedError(
            "compact=False keeps one edge per input slot. "
            "Omit edge_capacity or set compact=True."
        )
    xp = array_api_compat.array_namespace(extended_coord, nlist, mapping)
    dev = extended_coord.device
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
        Shape-static :class:`NeighborGraph` over the local atoms.
    atype_local
        Flat local atom types, ``(nf * nloc,)``.
    """
    xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
    dev = coord_ext.device
    nf, nloc, _ = nlist.shape
    nall = atype_ext.shape[1]
    coord_ext_3 = xp.reshape(coord_ext, (nf, nall, 3))
    if mapping is None:
        if nall != nloc:
            raise ValueError("Extended atoms require an explicit owner mapping.")
        mapping_g = xp.broadcast_to(
            xp.arange(nall, dtype=xp.int64, device=dev)[None, :], (nf, nall)
        )
    else:
        mapping_g = xp.reshape(mapping, (nf, nall))
    graph = from_dense_quartet(coord_ext_3, nlist, mapping_g, compact=False)
    atype_local = xp.reshape(xp_take_first_n(atype_ext, 1, nloc), (nf * nloc,))
    return graph, atype_local


def dense_pairs(
    extended_coord: Array,
    extended_atype: Array,
    centers: Array,
    center_types: Array,
    rcut: float,
    n_sources: int | None,
    *,
    ranked: bool,
) -> tuple[Array, Array, Array]:
    """Gather distances for ranking or displacements for a complete graph."""
    xp = array_api_compat.array_namespace(extended_coord)
    nf, nloc = center_types.shape
    nall = extended_atype.shape[1]
    diff, distance, keep = dense_pair_geometry(
        extended_coord, extended_atype, centers, center_types, rcut, n_sources
    )
    dst, neighbor = xp.nonzero(xp.reshape(keep, (nf * nloc, nall)))
    payload = xp.reshape(distance, (-1,)) if ranked else xp.reshape(diff, (-1, 3))
    return dst, neighbor, xp_take_rows(payload, dst * nall + neighbor)


def image_candidates(
    extended: Array,
    types: Array,
    centers: Array,
    center_types: Array,
    rcut: float,
    *,
    periodic: bool,
    allow_bins: bool = True,
    n_sources: int | None = None,
) -> tuple[Array, Array, Array]:
    """Return centers, image IDs and distances in extended image order.

    A stable distance ranking resolves ties without sorting the endpoints
    again. Trailing query points act only as centers in dense search.
    """
    if allow_bins and n_sources is None:
        pairs = bins.binned_pairs(
            extended, types, center_types.shape[1], rcut, periodic=periodic
        )
        if pairs is not None:
            return bins.order_by_image(*pairs)
    return dense_pairs(
        extended, types, centers, center_types, rcut, n_sources, ranked=True
    )


def dense_graph(
    coord: Array,
    atype: Array,
    box: Array | None,
    rcut: float,
    layout: GraphLayout | None = None,
    *,
    n_sources: int | None = None,
) -> NeighborGraph:
    """Collect all physical pairs, including the cutoff, before pair exclusions."""
    _, nloc = atype.shape
    extended, types, mapping, centers = extend_coordinates(
        coord, atype, box, rcut, n_sources=n_sources
    )
    dst, neighbor, edge_vec = dense_pairs(
        extended, types, centers, atype, rcut, n_sources, ranked=False
    )
    return _graph_from_extended_pairs(
        extended,
        mapping,
        nloc,
        dst,
        neighbor,
        layout or GraphLayout(),
        edge_vec=edge_vec,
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
    allow_bins: bool = True,
    preserve_holes: bool = False,
    pair_excl: PairExclusions | None = None,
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
    allow_bins
        Permit spatial bins above the measured size threshold.
    preserve_holes
        Whether mixed rows count excluded positions in their slot numbers.
    pair_excl
        Pair exclusions applied after selection without backfilling.
    n_sources
        Number of leading atom columns in each frame. Trailing query points
        act only as centers. By default every column is an atom.
    """
    xp = array_api_compat.array_namespace(coord)
    nf, nloc = atype.shape
    extended, types, mapping, centers = extend_coordinates(
        coord, atype, box, rcut, n_sources=n_sources
    )
    dst, source, distance = image_candidates(
        extended,
        types,
        centers,
        atype,
        rcut,
        periodic=box is not None,
        allow_bins=allow_bins,
        n_sources=n_sources,
    )
    ids = nearest_neighbors(dst, distance, nf * nloc, limit)
    dst, source = xp_take_rows(dst, ids), xp_take_rows(source, ids)
    g_nei, src, _ = _mapped_images(mapping, nloc, dst, source, None)
    src_coord = xp_take_rows(xp.reshape(extended, (-1, 3)), g_nei)
    edges = ImageEdges(xp.reshape(centers, (nf * nloc, 3)), dst, src, src_coord)
    return ranked_image_graph(
        edges,
        atype,
        rcut,
        [limit],
        pair_excl=pair_excl,
        edge_dtype=edge_dtype,
        coord_dtype=coord.dtype if coord_dtype is None else coord_dtype,
        sort_neighbors=not preserve_holes,
        mixed_types=True,
    )
