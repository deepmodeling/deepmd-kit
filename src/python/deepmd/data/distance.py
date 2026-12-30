# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Pair-clearance check for frame validity filtering.

A frame is admissible when every atom pair keeps the clearance the
training-frame filter prescribes, a minimum pair distance in Å. The quantity
compared against one is the margin

.. math::

   m = \min_{i<j} \frac{d_{ij}}{h_{t_i} + h_{t_j}},

with :math:`h_t` the half-threshold of type :math:`t` in Å. Every type carries
half of the filter distance, so the threshold of a pair is that distance and
the margin reduces to the minimum pair distance divided by it.
"""

from __future__ import (
    annotations,
)

import functools
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.dpmodel.neighbor.neighbor_stat import (
    reduce_cells,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)

if TYPE_CHECKING:
    from deepmd.data.fields import (
        DataRequirementItem,
    )

#: Pairs a row block of the single-frame scan holds at once.
_MIN_PAIR_DIST_BLOCK_PAIRS = 262_144
#: Frames a block of the batched scan needs to be worth its fixed cost. Below
#: it the frames are scanned one by one, which is what the batched scan spends
#: its per-block array operations on.
_MIN_PAIR_DIST_BATCH_FRAMES = 8


def pair_half_thresholds(min_dist: float, ntypes: int) -> np.ndarray:
    """
    Tabulate the half-threshold each type contributes to a pair.

    A pair's threshold is ``half[a] + half[b]``. Every type carries half of the
    filter distance, so the threshold of any pair is the distance itself and the
    margin reduces to the pair distance divided by it.

    Parameters
    ----------
    min_dist : float
        Filter distance in Å, the minimum pair distance a frame must keep.
    ntypes : int
        Number of types.

    Returns
    -------
    np.ndarray
        Half-thresholds in Å with shape ``(ntypes,)``.

    Raises
    ------
    ValueError
        If the distance is not positive.
    """
    if min_dist <= 0.0:
        raise ValueError(f"A pair distance threshold must be positive, got {min_dist}.")
    return np.full(ntypes, 0.5 * min_dist, dtype=np.float64)


@functools.lru_cache(maxsize=8)
def requirement_half_thresholds(min_dist: float, ntypes: int) -> np.ndarray:
    """
    Resolve and retain the half-thresholds a derived margin measures against.

    A reader scans every frame and every batch against one distance and one
    type count, so the table is resolved once per combination instead of once
    per scan. The result is shared and therefore read-only.

    Parameters
    ----------
    min_dist : float
        Filter distance in Å.
    ntypes : int
        Number of model types.

    Returns
    -------
    np.ndarray
        Half-thresholds in Å with shape ``(ntypes,)``.
    """
    table = pair_half_thresholds(min_dist, ntypes)
    table.flags.writeable = False
    return table


#: Positive half of the 26 nonzero lattice shifts in {-1, 0, 1}^3.
_HALF_SHIFTS = np.array(
    [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, -1, 0),
        (1, 0, 1),
        (1, 0, -1),
        (0, 1, 1),
        (0, 1, -1),
        (1, 1, 1),
        (1, 1, -1),
        (1, -1, 1),
        (1, -1, -1),
    ],
    dtype=np.float64,
)


def _active_half_shifts(cells: np.ndarray) -> np.ndarray:
    """Return half-shifts in {-1, 0, 1}^3 involving only coupled lattice axes.

    Uses exact zero inner products so skewed high-aspect-ratio cells are never
    misclassified as orthogonal.
    """
    gram = np.matmul(cells, np.swapaxes(cells, -1, -2))
    c01 = bool(np.any(gram[..., 0, 1] != 0.0))
    c02 = bool(np.any(gram[..., 0, 2] != 0.0))
    c12 = bool(np.any(gram[..., 1, 2] != 0.0))
    coupled = (c01 or c02, c01 or c12, c02 or c12)
    mask = np.ones(_HALF_SHIFTS.shape[0], dtype=bool)
    for axis, is_coupled in enumerate(coupled):
        if not is_coupled:
            mask &= _HALF_SHIFTS[:, axis] == 0.0
    return _HALF_SHIFTS[mask]


def _refine_voronoi_d2(
    diff: np.ndarray,
    d2: np.ndarray,
    shifts: np.ndarray,
) -> np.ndarray:
    """Refine rounded-image squared distances over +/-shift translations.

    Recomputes Cartesian differences only where ``2 |diff . shift| > ||shift||^2``
    to avoid catastrophic cancellation and large temporary arrays.
    """
    if shifts.size == 0:
        return d2
    best = d2.copy()
    batched = shifts.ndim == 3
    n_shifts = shifts.shape[1] if batched else shifts.shape[0]
    for index in range(n_shifts):
        shift = shifts[:, index, :] if batched else shifts[index]
        shift_sq = np.einsum("...i,...i->...", shift, shift)
        if batched:
            dot = np.einsum("f...i,fi->f...", diff, shift)
            thresh = shift_sq[:, *((np.newaxis,) * (diff.ndim - 2))]
        else:
            dot = diff @ shift
            thresh = shift_sq
        improve = (2.0 * np.abs(dot)) > (thresh * (1.0 - 1e-12))
        if not np.any(improve):
            continue
        if batched:
            idx = np.nonzero(improve)
            chosen_shift = shift[idx[0]]
            sign = np.where(dot[idx] > 0.0, -1.0, 1.0)
            shifted = diff[idx] + sign[:, np.newaxis] * chosen_shift
            cand = np.einsum("ij,ij->i", shifted, shifted)
            best[idx] = np.minimum(best[idx], cand)
        else:
            sign = np.where(dot[improve] > 0.0, -1.0, 1.0)
            shifted = diff[improve] + sign[:, np.newaxis] * shift
            cand = np.einsum("ij,ij->i", shifted, shifted)
            best[improve] = np.minimum(best[improve], cand)
    return best


def _rounded_displacements(
    diff: np.ndarray,
    lattice: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Compute squared distances, reducing Cartesian displacements in place."""
    if lattice is not None:
        # Fractional coordinates determine only the integer image. Subtracting
        # its translation in Cartesian space preserves a pair exactly at the
        # cutoff when no translation is needed, independent of batch grouping.
        cell, inverse = lattice
        image = diff @ inverse
        np.rint(image, out=image)
        diff -= image @ cell
    return np.einsum("...i,...i->...", diff, diff)


def compute_min_pair_margin_single(
    coord: np.ndarray,
    box: np.ndarray | None,
    atype: np.ndarray,
    half: np.ndarray,
    screened: bool = False,
) -> float:
    """
    Compute the minimum pair margin of a single frame.

    Pairs are visited in bounded row blocks, every one of them unless the scan
    is screened.

    Parameters
    ----------
    coord : np.ndarray
        Atomic coordinates, flattened with shape (natoms * 3,)
        or reshaped as (natoms, 3), in Å.
    box : np.ndarray or None
        Box vectors with shape (9,) for PBC, or None for non-PBC.
    atype : np.ndarray
        Atom types with shape (natoms,). Virtual atoms (type < 0)
        are excluded from the check.
    half : np.ndarray
        Half-threshold of every type with shape (ntypes,) in Å.
    screened : bool
        With ``screened=True``, stop once any pair is strictly closer than its
        threshold and skip non-orthogonal Voronoi shifts when half the cell
        height already exceeds the largest pair threshold.

    Returns
    -------
    float
        Minimum pair margin, or inf if fewer than 2 real atoms exist. With
        ``screened=True``, only the comparison ``margin >= 1`` is guaranteed.
    """
    coord = coord.reshape(-1, 3)

    real_mask = atype.ravel() >= 0
    real_half = np.asarray(half, dtype=np.float64)[atype.ravel()[real_mask]]
    return _scan_frame(coord[real_mask], real_half, box, screened)


def _scan_frame(
    real_coord: np.ndarray,
    real_half: np.ndarray,
    box: np.ndarray | None,
    screened: bool,
) -> float:
    """Scan one frame after removing virtual atoms and resolving thresholds."""
    real_coord = np.asarray(real_coord, dtype=np.float64)
    n_real = real_coord.shape[0]
    if n_real < 2:
        return float("inf")

    lattice = None
    shifts: np.ndarray | None = None
    safe_margin_sq = float("inf")
    if box is not None:
        raw_cell = np.asarray(box, dtype=np.float64).reshape(1, 3, 3)
        cell = reduce_cells(raw_cell)[0]
        inverse = np.linalg.inv(cell)
        real_coord = normalize_coord(real_coord, cell, inverse=inverse)
        lattice = (cell, inverse)
        half_shifts = _active_half_shifts(cell)
        if half_shifts.size:
            # Any nonzero shift from [-1/2, 1/2]^3 has length at least h_min / 2,
            # so pairs below h_min / (2 * max_threshold) need no extra shifts.
            h_min = float((1.0 / np.linalg.norm(inverse, axis=0)).min())
            max_threshold = 2.0 * float(real_half.max())
            if max_threshold > 0.0:
                safe_margin_sq = ((0.5 * h_min / max_threshold) ** 2) * (1.0 - 1e-12)
            if not (screened and safe_margin_sq >= 1.0):
                shifts = half_shifts @ cell

    block_size = max(1, min(n_real, _MIN_PAIR_DIST_BLOCK_PAIRS // n_real))
    min_margin_sq = float("inf")
    stop_below_sq = 1.0 if screened else 0.0
    for start in range(0, n_real, block_size):
        stop = min(start + block_size, n_real)
        diff = real_coord[np.newaxis, :, :] - real_coord[start:stop, np.newaxis, :]

        threshold = real_half[np.newaxis, :] + real_half[start:stop, np.newaxis]
        t2 = threshold * threshold
        d2 = _rounded_displacements(diff, lattice)
        rows = np.arange(stop - start, dtype=np.int64)
        d2[rows, start + rows] = np.inf
        block_min_sq = float((d2 / t2).min())
        candidate_min_sq = min(min_margin_sq, block_min_sq)
        if shifts is not None and candidate_min_sq > safe_margin_sq:
            d2 = _refine_voronoi_d2(diff, d2, shifts)
            d2[rows, start + rows] = np.inf
            block_min_sq = float((d2 / t2).min())
        min_margin_sq = min(min_margin_sq, block_min_sq)
        # A screened scan is settled by the first pair strictly inside its
        # window; an exhaustive one can stop only at zero, the margin's floor.
        if min_margin_sq < stop_below_sq or min_margin_sq == 0.0:
            break

    return float(np.sqrt(min_margin_sq))


def compute_min_pair_margin_batch(
    coord: np.ndarray,
    box: np.ndarray | None,
    atype: np.ndarray,
    half: np.ndarray,
    n_node: np.ndarray | None = None,
    screened: bool = False,
) -> np.ndarray:
    """
    Compute the minimum pair margin of every frame of a batch.

    Group frames by the number of real atoms. Large groups share an ordered
    scan along a lattice direction (see :func:`_min_pair_margin_block`).
    Small groups of unequal or padded frames use per-frame row blocks.

    Parameters
    ----------
    coord : np.ndarray
        Atomic coordinates, either `(nframes, natoms, 3)` (equivalently
        `(nframes, natoms * 3)`) for a rectangular batch, or `(nnodes, 3)`
        (equivalently `(nnodes * 3,)`) on the flat node axis of a ragged one,
        in Å.
    box : np.ndarray or None
        Box vectors with shape `(nframes, 9)` for periodic frames, or None.
    atype : np.ndarray
        Atom types, `(nframes, natoms)` or `(nnodes,)`. Virtual atoms
        (type < 0) are excluded from the check.
    half : np.ndarray
        Half-threshold of every type with shape `(ntypes,)` in Å.
    n_node : np.ndarray or None
        Per-frame atom counts of a ragged batch, with shape `(nframes,)`.
        None marks a rectangular batch.
    screened : bool
        With ``screened=True``, only the comparison ``margin >= 1`` is
        guaranteed. Use ``screened=False`` for the exact minimum.

    Returns
    -------
    np.ndarray
        Margin of every frame, with shape `(nframes,)`. A frame without a pair
        of real atoms carries inf.
    """
    half = np.asarray(half, dtype=np.float64)
    boxes = None if box is None else np.asarray(box).reshape(-1, 9)
    if n_node is None:
        atype = np.asarray(atype).reshape(len(atype), -1)
        nframes, natoms = atype.shape
        coord = np.asarray(coord).reshape(nframes, natoms, 3)
        real = atype >= 0
        if natoms > 0 and real.all():
            return _scan_uniform(coord, half[atype], boxes, screened)
        counts = real.sum(axis=1)
        positions = coord[real]
        halves = half[atype[real]]
    else:
        n_node = np.asarray(n_node).reshape(-1)
        coord = np.asarray(coord).reshape(-1, 3)
        atype = np.asarray(atype).reshape(-1)
        real = atype >= 0
        counts = np.bincount(
            np.repeat(np.arange(n_node.shape[0], dtype=np.int64), n_node)[real],
            minlength=n_node.shape[0],
        )
        positions = coord[real]
        halves = half[atype[real]]
    return _scan_by_atom_count(positions, halves, boxes, counts, screened)


def _scan_by_atom_count(
    positions: np.ndarray,
    halves: np.ndarray,
    boxes: np.ndarray | None,
    counts: np.ndarray,
    screened: bool,
) -> np.ndarray:
    """Scan frames of real atoms laid out on one flat node axis.

    Frames of equal atom count form the rectangular blocks the scan works on.
    A batch of the LMDB reader normally holds one count, and a padded
    rectangular batch reduces to one as soon as its filler atoms are left out,
    so this usually yields a single block; a block too small to pay for the
    batched scan is served frame by frame instead.

    Parameters
    ----------
    positions : np.ndarray
        Coordinates of the real atoms of every frame in order, `(nnodes, 3)`.
    halves : np.ndarray
        Half-threshold of each of those atoms, `(nnodes,)` in Å.
    boxes : np.ndarray or None
        Box vectors with shape `(nframes, 9)`, or None for open boundaries.
    counts : np.ndarray
        Real atom count of every frame, with shape `(nframes,)`.
    screened : bool
        Whether the scan is bounded at a margin of one.

    Returns
    -------
    np.ndarray
        Margin of every frame, with shape `(nframes,)`.
    """
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    margins = np.full(counts.shape[0], np.inf, dtype=np.float64)
    for size in np.unique(counts):
        if size < 2:
            continue
        rows = np.flatnonzero(counts == size)
        block_boxes = None if boxes is None else boxes[rows]
        if rows.shape[0] < _MIN_PAIR_DIST_BATCH_FRAMES:
            for index, row in enumerate(rows):
                start = offsets[row]
                cell = None if block_boxes is None else block_boxes[index]
                margins[row] = _scan_frame(
                    positions[start : start + size],
                    halves[start : start + size],
                    None if cell is None or not cell.any() else cell,
                    screened,
                )
            continue
        nodes = offsets[rows][:, np.newaxis] + np.arange(size, dtype=np.int64)
        margins[rows] = _scan_uniform(
            positions[nodes], halves[nodes], block_boxes, screened
        )
    return margins


def _scan_uniform(
    coord: np.ndarray,
    halves: np.ndarray,
    boxes: np.ndarray | None,
    screened: bool,
) -> np.ndarray:
    """Scan frames of one atom count, all of whose atoms are real.

    A cell of all zeros marks a frame without periodicity, which the readers
    may mix with periodic ones; the two kinds are scanned apart because the
    minimum image of a frame only exists with a cell.

    Parameters
    ----------
    coord : np.ndarray
        Coordinates with shape `(nframes, natoms, 3)`.
    halves : np.ndarray
        Half-threshold of every atom, `(nframes, natoms)` in Å.
    boxes : np.ndarray or None
        Box vectors with shape `(nframes, 9)`, or None for open boundaries.
    screened : bool
        Whether the scan is bounded at a margin of one.

    Returns
    -------
    np.ndarray
        Margin of every frame, with shape `(nframes,)`.
    """
    nframes, natoms = coord.shape[:2]
    if natoms < 2:
        return np.full(nframes, np.inf, dtype=np.float64)
    if boxes is None:
        return _min_pair_margin_block(coord, halves, None, screened)
    periodic = ~np.all(boxes == 0.0, axis=1)
    if periodic.all():
        return _min_pair_margin_block(coord, halves, boxes, screened)
    margins = np.empty(nframes, dtype=np.float64)
    if periodic.any():
        margins[periodic] = _min_pair_margin_block(
            coord[periodic], halves[periodic], boxes[periodic], screened
        )
    margins[~periodic] = _min_pair_margin_block(
        coord[~periodic], halves[~periodic], None, screened
    )
    return margins


def _min_pair_margin_block(
    coord: np.ndarray,
    halves: np.ndarray,
    box: np.ndarray | None,
    screened: bool = False,
) -> np.ndarray:
    """Minimum pair margin of frames of equal atom count.

    The atoms of every frame are ordered along one direction -- the lattice
    planes that lie furthest apart, or the widest Cartesian spread without a
    cell -- and each atom is paired with its successors in that order. A pair
    can only improve a frame's margin `m` when its distance falls below
    `m` times its own threshold, hence below `m` times twice the largest
    half-threshold the frame carries; the separation along the ordering
    direction only grows with the distance in the order, so a frame is
    finished as soon as every atom's window reaches that far. The scan
    therefore visits the successors that lie within one slab instead of every
    pair, and its bound is a bound on the margin rather than on the distance:
    the pair that minimizes the margin need not be the pair that minimizes the
    distance, and the scan never assumes it is.

    Under periodicity the order is cyclic and every unordered pair is met from
    both of its atoms, at the windows `shift` and `natoms - shift`. That is
    what lets the advance be measured in the direction of the order: the pair
    whose periodic image is close the other way around is met from its other
    atom, where the advance is short.

    Parameters
    ----------
    coord : np.ndarray
        Coordinates with shape `(nframes, natoms, 3)`. Every atom counts.
    halves : np.ndarray
        Half-threshold of every atom, `(nframes, natoms)` in Å.
    box : np.ndarray or None
        Box vectors with shape `(nframes, 9)`, or None for open boundaries.
    screened : bool
        Whether the scan is bounded at a margin of one.

    Returns
    -------
    np.ndarray
        Margin of every frame, with shape `(nframes,)`.
    """
    nframes, natoms = coord.shape[:2]
    if natoms < 2:
        return np.full(nframes, np.inf, dtype=np.float64)

    coord = np.ascontiguousarray(coord, dtype=np.float64)
    check_shifts: np.ndarray | None = None
    shifts_all: np.ndarray | None = None
    safe_margin_sq: np.ndarray | None = None
    if box is None:
        # Open boundaries: the order follows a Cartesian axis and a separation
        # along it is already a distance.
        spacing = np.ones((nframes, 3), dtype=np.float64)
        extent = np.ptp(coord, axis=1)
    else:
        cell = reduce_cells(np.asarray(box, dtype=np.float64))
        inverse = np.linalg.inv(cell)
        coord = normalize_coord(coord, cell, inverse=inverse)
        # Perpendicular width of each family of lattice planes: a fractional
        # separation of one along an axis is this distance in space.
        spacing = 1.0 / np.linalg.norm(np.swapaxes(inverse, -1, -2), axis=-1)
        extent = spacing

    # One direction serves the whole block, so it is the one that separates
    # the atoms of its worst frame the most.
    axis = int(np.argmax(extent.min(axis=0)))
    if box is None:
        projection = coord[:, :, axis]
    else:
        projection = (coord @ inverse[:, :, axis : axis + 1])[:, :, 0]
        projection -= np.floor(projection)
    order = np.argsort(projection, axis=1)
    if box is not None:
        # A second period makes each cyclic window a contiguous slice.
        order = np.tile(order, (1, 2))
    rows = np.arange(nframes, dtype=np.int64)[:, np.newaxis]
    coord = coord[rows, order]
    projection = projection[rows, order]
    if box is not None:
        projection[:, natoms:] += 1.0
    # Half-thresholds follow the atoms into the order, and the largest of a
    # frame turns its margin bound into a distance the scan can measure.
    widest = (2.0 * halves.max(axis=1)) ** 2
    halves = halves[rows, order]
    if box is not None:
        gram = np.matmul(cell, np.swapaxes(cell, -1, -2))
        non_ortho = (
            (gram[:, 0, 1] != 0.0) | (gram[:, 0, 2] != 0.0) | (gram[:, 1, 2] != 0.0)
        )
        safe_margin_sq = np.full(nframes, np.inf, dtype=np.float64)
        if non_ortho.any():
            h_min = spacing.min(axis=1)
            pos_w = non_ortho & (widest > 0.0)
            safe_margin_sq[pos_w] = (
                0.25 * h_min[pos_w] * h_min[pos_w] / widest[pos_w]
            ) * (1.0 - 1e-12)
        check_shifts = non_ortho & (safe_margin_sq < 1.0) if screened else non_ortho
        if check_shifts.any():
            half_shifts = _active_half_shifts(cell[check_shifts])
            shifts_all = np.matmul(half_shifts[np.newaxis, :, :], cell)

    minima = np.full(nframes, np.inf, dtype=np.float64)
    active = np.arange(nframes, dtype=np.int64)
    shift = 1
    while active.size and shift < natoms:
        width = natoms if box is not None else natoms - shift
        head = slice(0, width)
        partner = slice(shift, shift + width)
        diff = coord[active, partner] - coord[active, head]
        threshold = halves[active, head] + halves[active, partner]
        t2 = threshold * threshold
        lattice = None if box is None else (cell[active], inverse[active])
        d2 = _rounded_displacements(diff, lattice)
        minima[active] = np.minimum(minima[active], (d2 / t2).min(axis=1))
        if shifts_all is not None:
            assert check_shifts is not None and safe_margin_sq is not None
            refine_local = np.flatnonzero(
                check_shifts[active] & (minima[active] > safe_margin_sq[active])
            )
            if refine_local.size:
                refine_frames = active[refine_local]
                refined_d2 = _refine_voronoi_d2(
                    diff[refine_local], d2[refine_local], shifts_all[refine_frames]
                )
                minima[refine_frames] = np.minimum(
                    minima[refine_frames], (refined_d2 / t2[refine_local]).min(axis=1)
                )

        pending = minima[active]
        if screened:
            # No frame needs its window to travel further than one margin's
            # worth: beyond that only a pair already outside its own window
            # could still be found, which cannot change the frame's side. A
            # frame that has reached one therefore keeps the exact margin,
            # because from then on this bound is its running minimum.
            pending = np.minimum(pending, 1.0)
        advance = projection[active, partner] - projection[active, head]
        reach = advance * spacing[active, axis, np.newaxis]
        settled = (reach**2 >= (pending * widest[active])[:, np.newaxis]).all(axis=1)
        active = active[~settled]
        shift += 1
    return np.sqrt(minima)


def assign_pair_margin(
    batch: dict[str, Any],
    requirement: DataRequirementItem,
    ntypes: int,
    *,
    types: np.ndarray | None,
    boxes: np.ndarray | None,
    n_node: np.ndarray | None = None,
) -> None:
    """Derive the per-frame filter margin from a reader's selected geometry."""
    coord = batch.get("coord")
    if not isinstance(coord, np.ndarray) or not isinstance(types, np.ndarray):
        batch.pop("pair_margin", None)
        batch["find_pair_margin"] = np.float32(0)
        return
    margins = compute_min_pair_margin_batch(
        coord,
        boxes,
        types,
        requirement_half_thresholds(float(requirement.default), ntypes),
        n_node=n_node,
        screened=True,
    )
    batch["pair_margin"] = margins.reshape(-1, 1).astype(
        requirement.resolved_dtype, copy=False
    )
    batch["find_pair_margin"] = np.float32(1)


def pair_margin_frame_mask(
    batch: dict[str, Any],
    enabled: bool,
) -> np.ndarray | None:
    """Mark the frames of a batch whose atom pairs all clear their window.

    The margin already includes the distance threshold. A pair exactly
    at its threshold is admissible.

    Parameters
    ----------
    batch : dict[str, Any]
        Normalized NumPy batch carrying the derived `pair_margin` field,
        which holds each frame's margin against the filter distance.
    enabled : bool
        Whether the pair-clearance filter is configured for this data.

    Returns
    -------
    np.ndarray or None
        Boolean mask with shape (nframes,), or None when the filter is
        disabled.

    Raises
    ------
    RuntimeError
        If the batch carries a placeholder instead of a derived margin,
        which would otherwise accept every frame silently.
    """
    if not enabled:
        return None
    if not batch.get("find_pair_margin", False):
        raise RuntimeError(
            "The pair-clearance filter is enabled, but the data source did not "
            "derive the pair margin of the batch."
        )
    return batch["pair_margin"].reshape(-1) >= 1.0
