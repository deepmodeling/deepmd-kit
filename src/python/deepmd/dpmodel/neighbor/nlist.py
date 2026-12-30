# SPDX-License-Identifier: LGPL-3.0-or-later
"""Periodic images, all-pairs geometry and ordered neighbor rows."""

from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_take_along_axis,
    xp_take_first_n,
)

from .region import (
    image_order,
    normalize_coord,
    to_face_distance,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )


def _arange_nbuff(nbuff: Array, index: int, xp: Any, device: Any) -> Array:
    bound = int(nbuff[index])
    return xp.arange(-bound, bound + 1, 1, dtype=xp.int64, device=device)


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
    pair_excl: "PairExcludeMask | None" = None,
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
    pair_excl: "PairExcludeMask | None",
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
    pair_excl : PairExcludeMask or None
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
    if pair_excl is None or len(pair_excl.get_exclude_types()) == 0:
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
    pair_excl: "PairExcludeMask | None" = None,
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
        ret_nlist.append(xp.where(active, selected, -1))
    return xp.concat(ret_nlist, axis=-1)


def _pad_rows(rows: Array, limit: int) -> Array:
    """Append vacancies to a short row after all selection steps."""
    nf, nloc, width = rows.shape
    if width >= limit:
        return rows
    xp = array_api_compat.array_namespace(rows)
    padding = xp.full(
        (nf, nloc, limit - width),
        -1,
        dtype=rows.dtype,
        device=array_api_compat.device(rows),
    )
    return xp.concat((rows, padding), axis=-1)


def format_nlist(
    extended_coord: Array,
    nlist: Array,
    nnei: int,
    rcut: float,
    extra_nlist_sort: bool = False,
    *,
    real_atoms: Array | None = None,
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

    Returns
    -------
    Array
        Selected indices with shape (nf, nloc, nnei) and -1 for missing slots.
    """
    xp = array_api_compat.array_namespace(extended_coord, nlist)
    nf, nloc, width = nlist.shape
    positions = xp.reshape(extended_coord, (nf, -1, 3))
    centers = positions[:, :nloc, :]
    valid = (nlist >= 0) & (nlist < positions.shape[1])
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
        order = xp.argsort(keys, axis=-1, stable=True)[..., : min(nnei, width)]
        selected = xp_take_along_axis(selected, order, axis=-1)
    return _pad_rows(selected, nnei)


def get_multiple_nlist_key(rcut: float, nsel: int) -> str:
    return str(rcut) + "_" + str(nsel)


def build_multiple_neighbor_list(
    coord: Array,
    nlist: Array,
    rcuts: list[float],
    nsels: list[int],
) -> dict[str, Array]:
    """Input one neighbor list, and produce multiple neighbor lists with
    different cutoff radius and numbers of selection out of it.  The
    required rcuts and nsels should be smaller or equal to the input nlist.

    Parameters
    ----------
    coord : Array
        exptended coordinates of shape [batch_size, nall x 3]
    nlist : Array
        Neighbor list of shape [batch_size, nloc, nsel], the neighbors
        should be stored in an ascending order.
    rcuts : list[float]
        list of cut-off radius in ascending order.
    nsels : list[int]
        maximal number of neighbors in ascending order.

    Returns
    -------
    nlist_dict : dict[str, Array]
        A dict of nlists, key given by get_multiple_nlist_key(rc, nsel)
        value being the corresponding nlist.

    """
    xp = array_api_compat.array_namespace(coord, nlist)
    assert len(rcuts) == len(nsels)
    if len(rcuts) == 0:
        return {}
    nb, nloc, nsel = nlist.shape
    if nsel < nsels[-1]:
        pad = -1 * xp.ones(
            (nb, nloc, nsels[-1] - nsel),
            dtype=nlist.dtype,
            device=array_api_compat.device(nlist),
        )
        nlist = xp.concat([nlist, pad], axis=-1)
        nsel = nsels[-1]
    coord1 = xp.reshape(coord, (nb, -1, 3))
    coord0 = xp_take_first_n(coord1, 1, nloc)
    nlist_mask = nlist == -1
    tnlist_0 = xp.where(nlist_mask, xp.zeros_like(nlist), nlist)
    index = xp.tile(xp.reshape(tnlist_0, (nb, nloc * nsel, 1)), (1, 1, 3))
    coord2 = xp_take_along_axis(coord1, index, axis=1)
    coord2 = xp.reshape(coord2, (nb, nloc, nsel, 3))
    diff = coord2 - coord0[:, :, None, :]
    rr = xp.linalg.vector_norm(diff, axis=-1)
    rr = xp.where(nlist_mask, xp.full_like(rr, float("inf")), rr)
    nlist0 = nlist
    ret = {}
    for rc, ns in zip(rcuts[::-1], nsels[::-1], strict=True):
        tnlist_1 = nlist0[:, :, :ns]
        tnlist_1 = xp.where(rr[:, :, :ns] > rc, xp.full_like(tnlist_1, -1), tnlist_1)
        ret[get_multiple_nlist_key(rc, ns)] = tnlist_1
    return ret


def extend_coord_with_ghosts(
    coord: Array,
    atype: Array,
    cell: Array | None,
    rcut: float,
    nbuff: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Extend the coordinates of the atoms by appending periodic images.
    The number of images is large enough to ensure all the neighbors
    within rcut are appended.

    Parameters
    ----------
    coord : Array
        original coordinates of shape [-1, nloc*3].
    atype : Array
        atom type of shape [-1, nloc].
    cell : Array
        simulation cell tensor of shape [-1, 9].
    rcut : float
        the cutoff radius
    nbuff : Array, optional
        Integer periodic-image bounds of shape [3], shared across frames.
        If omitted, compute the bounds from the supplied cells and cutoff.

    Returns
    -------
    extended_coord: Array
        extended coordinates of shape [-1, nall*3].
    extended_atype: Array
        extended atom type of shape [-1, nall].
    index_mapping: Array
        mapping extended index to the local index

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
            to_face = to_face_distance(cell)
            nbuff = xp.astype(xp.ceil(rcut / to_face), xp.int64)
            nbuff = xp.max(nbuff, axis=0)
        device = array_api_compat.device(coord)
        xi = _arange_nbuff(nbuff, 0, xp, device)
        yi = _arange_nbuff(nbuff, 1, xp, device)
        zi = _arange_nbuff(nbuff, 2, xp, device)
        xyz = xp.linalg.outer(
            xi, xp.asarray([1, 0, 0], device=array_api_compat.device(xi))
        )[:, xp.newaxis, xp.newaxis, :]
        xyz = (
            xyz
            + xp.linalg.outer(
                yi, xp.asarray([0, 1, 0], device=array_api_compat.device(yi))
            )[xp.newaxis, :, xp.newaxis, :]
        )
        xyz = (
            xyz
            + xp.linalg.outer(
                zi, xp.asarray([0, 0, 1], device=array_api_compat.device(zi))
            )[xp.newaxis, xp.newaxis, :, :]
        )
        xyz = xp.reshape(xyz, (-1, 3))
        xyz = xp.astype(xyz, coord.dtype)
        shift_idx = xp.take(xyz, image_order(xyz), axis=0)
        ns, _ = shift_idx.shape
        nall = ns * nloc
        # Contract lattice indices with the cell vectors of each frame.
        shift_vec = xp.tensordot(shift_idx, cell, axes=([1], [1]))
        shift_vec = xp.permute_dims(shift_vec, (1, 0, 2))
        extend_coord = coord[:, None, :, :] + shift_vec[:, :, None, :]
        extend_atype = xp.tile(atype[:, :, xp.newaxis], (1, ns, 1))
        extend_aidx = xp.tile(aidx[:, :, xp.newaxis], (1, ns, 1))

    return (
        xp.reshape(extend_coord, (nf, nall * 3)),
        xp.reshape(extend_atype, (nf, nall)),
        xp.reshape(extend_aidx, (nf, nall)),
    )
