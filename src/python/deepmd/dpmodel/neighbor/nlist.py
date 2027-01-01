# SPDX-License-Identifier: LGPL-3.0-or-later
"""Periodic images, all-pairs geometry and ordered neighbor rows."""

from typing import (
    TYPE_CHECKING,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_take_along_axis,
    xp_take_first_n,
)

from .region import (
    cell_indices,
    image_bounds,
    image_shifts,
    image_translations,
    normalize_coord,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExclusions,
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


def extend_input_and_build_neighbor_list(
    coord: Array,
    atype: Array,
    rcut: float,
    sel: list[int],
    mixed_types: bool = False,
    box: Array | None = None,
    pair_excl: "PairExclusions | None" = None,
) -> tuple[Array, Array, Array, Array]:
    """Return extended positions, types, owners and selected image rows."""
    extended_coord, extended_atype, mapping, _ = extend_coordinates(
        coord, atype, box, rcut
    )
    nlist = build_neighbor_list(
        extended_coord,
        extended_atype,
        atype.shape[1],
        rcut,
        sel,
        distinguish_types=(not mixed_types),
        pair_excl=pair_excl,
    )
    return extended_coord, extended_atype, mapping, nlist


def apply_pair_exclusion_nlist(
    nlist: Array,
    atype_ext: Array,
    pair_excl: "PairExclusions | None",
) -> Array:
    """Apply model-level pair-type exclusion to a dense neighbor list.

    Replaces excluded neighbor entries with ``-1`` so that downstream
    descriptors see them as empty slots.  Identity (returns ``nlist``
    unchanged) when *pair_excl* is ``None`` or its exclude-types list is
    empty.

    This is the nlist-representation counterpart of
    :func:`deepmd.dpmodel.neighbor.graph.apply_pair_exclusion`.

    Parameters
    ----------
    nlist : Array
        Dense neighbor list of shape ``(nf, nloc, nnei)``.  Entries equal
        to ``-1`` indicate empty / padding slots.
    atype_ext : Array
        Extended atom types of shape ``(nf, nall)``.
    pair_excl : PairExclusions or None
        Exclusion mask object, or ``None`` / empty to skip.

    Returns
    -------
    Array
        Neighbor list of the same shape with excluded entries set to ``-1``.
        Erasing ``-1`` entries a second time is a no-op (idempotent).

    Notes
    -----
    The provider applies model-level exclusions once before conversion to
    graph edges. Descriptor-level exclusions act on the selected slots.
    """
    if pair_excl is None or pair_excl.excluded_pair_count == 0:
        return nlist
    xp = array_api_compat.array_namespace(nlist, atype_ext)
    pair_mask = pair_excl(nlist, atype_ext)
    return xp.where(pair_mask == 1, nlist, xp.full_like(nlist, -1))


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
    return diff, dist, keep


def build_neighbor_list(
    coord: Array,
    atype: Array,
    nloc: int,
    rcut: float,
    sel: int | list[int],
    distinguish_types: bool = True,
    pair_excl: "PairExclusions | None" = None,
) -> Array:
    """Select nearest image indices in stable distance order.

    Parameters
    ----------
    coord, atype
        Extended positions with shape (nf, nall, 3) or (nf, 3 * nall)
        and types with shape (nf, nall). Negative types mark padding.
    nloc
        Number of local centers at the start of each frame.
    rcut
        Inclusive cutoff in Å.
    sel
        Total mixed limit or per-type limits.
    distinguish_types
        Apply type quotas after taking the nearest sum(sel) candidates.
    pair_excl
        Excluded pairs leave empty slots without backfilling.

    Returns
    -------
    Array
        Selected image indices with shape (nf, nloc, sum(sel)).
        Empty slots contain -1.
    """
    xp = array_api_compat.array_namespace(coord, atype)
    nf, nall = atype.shape
    coord = xp.reshape(coord, (nf, nall, 3))
    if isinstance(sel, int):
        sel = [sel]
    limit = sum(sel)
    _, distance, keep = dense_pair_geometry(
        coord, atype, coord[:, :nloc, :], atype[:, :nloc], rcut
    )
    keys = xp.where(keep, distance, xp.inf)
    order = xp.argsort(keys, axis=-1, stable=True)[..., : min(limit, nall)]
    nlist = xp.where(xp_take_along_axis(keep, order, axis=2), order, -1)
    nlist = _pad_rows(xp.astype(nlist, xp.int64, copy=False), limit)
    if distinguish_types:
        nlist = nlist_distinguish_types(nlist, atype, sel)
    return apply_pair_exclusion_nlist(nlist, atype, pair_excl)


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
        device=array_api_compat.device(rows),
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
    center = xp.arange(nloc, dtype=nlist.dtype, device=array_api_compat.device(nlist))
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
        xp.arange(nloc, dtype=xp.int64, device=array_api_compat.device(atype))[
            xp.newaxis, :
        ],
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
        if nbuff is None:
            nbuff = image_bounds(cell, rcut)
        shift_idx = image_shifts(nbuff)
        ns, _ = shift_idx.shape
        nall = ns * nloc
        shift_vec = image_translations(shift_idx, cell[:, None, :, :])
        extend_coord = coord[:, None, :, :] + shift_vec[:, :, None, :]
        extend_atype = xp.tile(atype[:, :, xp.newaxis], (1, ns, 1))
        extend_aidx = xp.tile(aidx[:, :, xp.newaxis], (1, ns, 1))

    return (
        xp.reshape(extend_coord, (nf, nall * 3)),
        xp.reshape(extend_atype, (nf, nall)),
        xp.reshape(extend_aidx, (nf, nall)),
    )
