# SPDX-License-Identifier: LGPL-3.0-or-later
"""ASE searches for full and bounded neighbor graphs.

A full search returns directed pairs and lattice shifts for differentiable
geometry. A caller-owned ASE list supplies periodic images for selection
by distance or expansion into virtual sites.
"""

from __future__ import (
    annotations,
)

from itertools import (
    pairwise,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.dpmodel.neighbor.region import (
    image_order,
    normalize_coord,
)

from .builder import (
    ImageEdges,
    finalize_neighbor_graph,
)
from .from_ijs import (
    neighbor_graph_from_ijs,
)
from .selection import (
    rank_candidate_rows,
)

if TYPE_CHECKING:
    from ase.neighborlist import (
        NewPrimitiveNeighborList,
    )

    from deepmd.dpmodel.array_api import (
        Array,
    )

    from .graph import (
        GraphLayout,
        NeighborGraph,
        PairExcludeMask,
    )


def ase_search_ijs(
    positions: np.ndarray, cell: np.ndarray | None, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return directed ASE neighbor pairs and integer lattice shifts."""
    try:
        from ase import (
            Atoms,
        )
        from ase.neighborlist import (
            neighbor_list,
        )
    except ImportError as e:
        raise ImportError(
            "build_neighbor_graph_ase requires the optional 'ase' package; "
            "install ase or use neighbor-graph method 'dense'."
        ) from e

    atoms = Atoms(positions=positions, cell=cell, pbc=cell is not None)
    return neighbor_list("ijS", atoms, rcut)


def _search_frames(
    coord: Array, atype: Array, box: Array | None, n_node: Array | None, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Search each nonempty frame and restore its original local atom indices."""

    def _to_cpu_numpy(x: Array) -> np.ndarray:
        return np.asarray(x.detach().cpu()) if hasattr(x, "detach") else np.asarray(x)

    coord_np = _to_cpu_numpy(coord)
    atype_np = _to_cpu_numpy(atype)
    if n_node is None:
        if (
            coord_np.ndim != 3
            or coord_np.shape[-1] != 3
            or atype_np.shape != coord_np.shape[:2]
        ):
            raise ValueError(
                "rectangular coord and atype must match; packed coordinates require n_node"
            )
        nf, nloc = coord_np.shape[:2]
        counts = np.full(nf, nloc, dtype=np.int64)
    else:
        counts = _to_cpu_numpy(n_node)
        if (
            counts.ndim != 1
            or counts.dtype.kind not in "iu"
            or np.any(counts < 0)
            or coord_np.shape != (sum(counts.tolist()), 3)
            or atype_np.shape != (coord_np.shape[0],)
        ):
            raise ValueError(
                "packed coord and atype must match the per-frame n_node counts"
            )
        counts = counts.astype(np.int64, copy=False)
        nf = len(counts)
    coord_np = coord_np.reshape(-1, 3)
    atype_np = atype_np.reshape(-1)
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    box_np = _to_cpu_numpy(box).reshape(nf, 3, 3) if box is not None else None

    centers, neighbors, shifts, frames = [], [], [], []
    for frame, (start, end) in enumerate(pairwise(offsets)):
        keep = np.flatnonzero(atype_np[start:end] >= 0)
        if not keep.size:
            continue
        cell = None if box_np is None else box_np[frame]
        i, j, image = ase_search_ijs(coord_np[start:end][keep], cell, rcut)
        centers.append(keep[i])
        neighbors.append(keep[j])
        shifts.append(np.asarray(image, dtype=np.int64).reshape(-1, 3))
        frames.append(np.full(i.shape, frame, dtype=np.int64))
    i = np.concatenate(centers) if centers else np.empty(0, dtype=np.int64)
    j = np.concatenate(neighbors) if neighbors else np.empty(0, dtype=np.int64)
    image = np.concatenate(shifts) if shifts else np.empty((0, 3), dtype=np.int64)
    frame_id = np.concatenate(frames) if frames else np.empty(0, dtype=np.int64)
    return i, j, image, frame_id, counts


def build_neighbor_graph_ase(
    coord: Array,
    atype: Array,
    box: Array | None,
    rcut: float,
    layout: GraphLayout | None = None,
    *,
    n_node: Array | None = None,
    with_csr: bool = False,
    canonicalize: bool = False,
    pair_excl: PairExcludeMask | None = None,
    compact: bool = False,
) -> NeighborGraph:
    """Build a full neighbor graph using the ASE cell list.

    Per frame, ASE ``neighbor_list("ijS", atoms, rcut)`` returns center ``i``,
    neighbor ``j`` and periodic shift ``S`` such that the neighbor image sits at
    ``positions[j] + S @ cell``. These map directly to the graph convention
    (src=neighbor=j, dst=center=i), and the edge list is fed to
    :func:`neighbor_graph_from_ijs` which recomputes ``edge_vec`` from
    ``coord``/``box`` (ASE's distance vectors are discarded for convention +
    differentiability consistency).

    Parameters
    ----------
    coord
        Rectangular (nf, nloc, 3) or frame-major packed (N, 3) coordinates.
    atype
        (nf, nloc) or packed (N,) local atom types; ``type < 0`` marks a virtual atom, excluded
        as center and neighbor (the search itself is type-blind).
    box
        (nf, 3, 3) simulation cell, or ``None`` for non-periodic.
    rcut
        cutoff radius.
    layout
        edge-axis length policy; ``None`` => dynamic (torch) with ``min_edges`` guards.
    n_node
        For packed coordinates and flat atom types, the number of nodes in each frame.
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

    Returns
    -------
    graph
        The carry-all :class:`NeighborGraph` over the LOCAL atoms
        (one contiguous block per frame), with ``edge_vec`` recomputed
        differentiably from ``coord``/``box``.

    Raises
    ------
    ImportError
        if the optional ``ase`` package is not installed.
    """
    i_all, j_all, shifts, frame_ids, counts = _search_frames(
        coord, atype, box, n_node, rcut
    )
    graph = neighbor_graph_from_ijs(
        i_all,
        j_all,
        shifts,
        coord,
        box,
        frame_ids,
        counts,
        layout=layout,
    )
    # ASE emits ascending centers. Restoring the ascending real-atom
    # indices and concatenating frames in order preserve that property.
    return finalize_neighbor_graph(
        graph,
        int(counts.sum()),
        atype=atype,
        pair_excl=pair_excl,
        compact=compact,
        with_csr=with_csr,
        canonicalize=canonicalize,
        destination_sorted=True,
    )


def image_ranks(offsets: np.ndarray) -> np.ndarray:
    """Rank represented cells in shell order, reserving zero for local sites."""
    # Linear indices preserve lexicographic order within each shell. The
    # cell bounds define the strides without allocating the lattice grid.
    lower = np.array([axis.min(initial=0) for axis in offsets.T])
    upper = np.array([axis.max(initial=0) for axis in offsets.T])
    shape = upper - lower + 1
    indices = np.ravel_multi_index((offsets - lower).T, shape)
    cells = np.unique(indices)
    shifts = np.stack(np.unravel_index(cells, shape), axis=1) + lower
    order = image_order(shifts)
    rank = np.empty_like(order)
    rank[order] = np.cumsum(np.any(shifts[order] != 0, axis=1))
    return rank[np.searchsorted(cells, indices)]


def ase_candidates(
    nl: NewPrimitiveNeighborList,
    positions: np.ndarray,
    atype: np.ndarray,
    cell: np.ndarray | None,
    rcut: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refresh one frame's ASE pairs and measure their current distances.

    Returns
    -------
    dst, src, images, shifts, distance
        Center indices, local neighbor indices, periodic source coordinates,
        integer cell shifts and search distances in ASE order within each row.
        Phantom and out-of-cutoff candidates have infinite distance.
    """
    natoms = positions.shape[0]
    cell_3x3 = (
        np.zeros((3, 3), dtype=np.float64) if cell is None else cell.reshape(3, 3)
    )
    pbc = np.repeat(cell is not None, 3)
    # ASE permits each endpoint to move by one skin before rebuilding.
    # A scalar cutoff bounds the pair distance directly, whereas ASE
    # adds the two radii for per-atom cutoffs. Its search uses strict <.
    radius = np.nextafter(rcut + 2 * nl.skin, np.inf)
    if np.isscalar(nl.cutoffs):
        covers_model = nl.cutoffs >= radius
    else:
        covers_model = len(nl.cutoffs) == natoms and np.all(nl.cutoffs >= radius / 2)
    # ASE update checks cell and displacement only, and assumes a
    # nonempty set of atoms with the same shape as the cached positions.
    if (
        not nl.bothways
        or nl.self_interaction
        or nl.use_scaled_positions
        or not nl.nupdates
        or not natoms
        or nl.positions.shape != positions.shape
        or not covers_model
    ):
        nl.bothways = True
        nl.self_interaction = False
        # Inference supplies Cartesian positions and tracks motion in angstrom.
        nl.use_scaled_positions = False
        if not covers_model:
            nl.cutoffs = radius
        nl.build(pbc, cell_3x3, positions)
    else:
        nl.update(pbc, cell_3x3, positions)

    dst, src, shifts = nl.pair_first, nl.pair_second, nl.offset_vec
    # ASE's sorted pair key can interleave centers when the pair count is
    # smaller than the atom count. Restore contiguous center rows.
    if np.any(dst[1:] < dst[:-1]):
        order = np.argsort(dst, kind="stable")
        dst, src, shifts = dst[order], src[order], shifts[order]
    dtype = np.result_type(positions, shifts, cell_3x3)
    images = np.asarray(positions, dtype=dtype).take(src, axis=0)
    if cell is not None:
        images += shifts @ cell_3x3
    dx, dy, dz = (images - positions.take(dst, axis=0)).T
    distance = np.sqrt(dx * dx + dy * dy + dz * dz)
    valid = (atype[dst] >= 0) & (atype[src] >= 0) & (distance <= rcut)
    distance[~valid] = np.inf
    return dst, src, images, shifts, distance


def _bounded_edges(
    dst: np.ndarray,
    src: np.ndarray,
    shifts: np.ndarray | None,
    distance: np.ndarray,
    nloc: int,
    limit: int,
    radius: float,
) -> np.ndarray:
    """Resolve equal distances by image and owner before truncating each row."""
    # Keep the complete group at the last slot, including ties beyond limit.
    counts = np.bincount(dst, minlength=nloc)
    ids, slots = rank_candidate_rows(distance, counts, len(distance), radius)
    lengths = distance[ids]
    equal = (slots[1:] != 0) & (lengths[1:] == lengths[:-1])
    if np.any(equal):
        # A new row or distance starts a group. Assign its ID before
        # extending the tie mask to include the group's first edge.
        tied = np.concatenate(([False], equal))
        group = np.cumsum(~tied)
        tied[:-1] |= equal
        edges = ids[tied]
        priority = src[edges]
        if shifts is not None:
            priority += image_ranks(shifts.take(edges, axis=0)) * nloc
        ids[tied] = edges[np.lexsort((priority, group[tied]))]
    return ids[slots < limit]


def ase_image_edges(
    neighbor_list: NewPrimitiveNeighborList,
    coords: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None,
    radius: float,
    *,
    limit: int | None = None,
    displacement: np.ndarray | None = None,
) -> ImageEdges:
    """Collect ASE image edges for a batch of frames.

    Site expansion needs every candidate and the relative order of its
    periodic cell. For ordinary bounded neighborhoods, ``limit`` selects
    the nearest images before transfer to the model device.

    Returns
    -------
    ImageEdges
        Physical coordinates with shape (N, 3), flat center and owner IDs,
        and source image coordinates with shape (E, 3). The same owner can
        occur in multiple images. Periodic candidates for site expansion
        also carry their translation ranks.
    """
    if displacement is not None:
        # Both endpoints can move toward each other from outside the physical
        # cutoff. Rank the sites only after adding their offsets.
        radius += 2 * np.linalg.norm(displacement, axis=-1).max(initial=0.0)
        limit = None
    nf, nloc = atype.shape
    coords = np.asarray(coords, dtype=np.float64).reshape(nf, nloc, 3)
    if box is not None:
        # Image priority is relative to the wrapped owners. Wrap in the
        # search precision to distinguish near ties before site expansion.
        box = np.asarray(box, dtype=np.float64).reshape(nf, 3, 3)
        coords = normalize_coord(coords, box)
    frames = []
    ranks = []
    for frame in range(nf):
        cell = None if box is None else box[frame].reshape(3, 3)
        dst, src, images, offsets, distance = ase_candidates(
            neighbor_list, coords[frame], atype[frame], cell, radius
        )
        if limit is None:
            ids = np.flatnonzero(distance <= radius)
            if cell is not None:
                ranks.append(image_ranks(offsets.take(ids, axis=0)))
        else:
            shifts = offsets if cell is not None else None
            ids = _bounded_edges(dst, src, shifts, distance, nloc, limit, radius)
        offset = frame * nloc
        frames.append((dst[ids] + offset, src[ids] + offset, images.take(ids, axis=0)))

    def combine(parts: tuple[np.ndarray, ...]) -> np.ndarray:
        return parts[0] if nf == 1 else np.concatenate(parts)

    dst, src, images = (combine(parts) for parts in zip(*frames, strict=True))
    return ImageEdges(
        coords.reshape(-1, 3),
        dst,
        src,
        np.asarray(images, dtype=np.float64),
        combine(tuple(ranks)) if ranks else None,
    )
