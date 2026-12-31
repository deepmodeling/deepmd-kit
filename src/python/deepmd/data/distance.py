# SPDX-License-Identifier: LGPL-3.0-or-later
"""Minimum separation of distinct real atoms for the training frame filter.

The pair margin is the shortest interatomic distance in Å, including periodic
images, divided by the positive filter distance. A frame passes at margin one.
"""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.dpmodel.neighbor.neighbor_stat import (
    reduce_cells,
)
from deepmd.dpmodel.neighbor.region import (
    inverse_cell,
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
    threshold: float,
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
    threshold : float
        Minimum separation in Å.
    screened : bool
        With ``screened=True``, stop once any pair is strictly closer than its
        threshold and skip non-orthogonal Voronoi shifts when half the cell
        height already exceeds the threshold.

    Returns
    -------
    float
        Minimum pair margin, or inf if fewer than 2 real atoms exist. With
        ``screened=True``, only the comparison ``margin >= 1`` is guaranteed.
    """
    coord = coord.reshape(-1, 3)

    real_mask = atype.ravel() >= 0
    positions = coord[real_mask]
    _check_inputs(positions, box, threshold)
    return _scan_frame(positions, threshold, box, screened)


def _check_inputs(
    real_coord: np.ndarray, box: np.ndarray | None, threshold: float
) -> None:
    """Validate the physical rows before either distance reduction."""
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"Expected a positive finite pair distance, got {threshold}.")
    if not np.isfinite(real_coord).all():
        raise ValueError("Non-finite atom coordinates in the distance filter.")
    if box is not None and not np.isfinite(box).all():
        raise ValueError("Non-finite cell in the distance filter.")


def _scan_frame(
    real_coord: np.ndarray,
    threshold: float,
    box: np.ndarray | None,
    screened: bool,
) -> float:
    """Scan real positions in blocks bounded by the number of atom pairs."""
    real_coord = np.asarray(real_coord, dtype=np.float64)
    n_real = real_coord.shape[0]
    if n_real < 2:
        return float("inf")

    lattice = None
    shifts: np.ndarray | None = None
    safe_d2 = float("inf")
    cutoff_sq = threshold * threshold
    if box is not None:
        raw_cell = np.asarray(box, dtype=np.float64).reshape(1, 3, 3)
        cell = reduce_cells(raw_cell)[0]
        inverse = inverse_cell(cell)
        real_coord = normalize_coord(real_coord, cell, inverse=inverse)
        lattice = (cell, inverse)
        half_shifts = _active_half_shifts(cell)
        if half_shifts.size:
            # Any nonzero shift from the rounded image is at least half
            # the minimum lattice height away from the origin.
            h_min = float((1.0 / np.linalg.norm(inverse, axis=0)).min())
            safe_d2 = 0.25 * h_min * h_min * (1.0 - 1e-12)
            if not (screened and safe_d2 >= cutoff_sq):
                shifts = half_shifts @ cell

    block_size = max(1, min(n_real, _MIN_PAIR_DIST_BLOCK_PAIRS // n_real))
    minimum = float("inf")
    for start in range(0, n_real, block_size):
        stop = min(start + block_size, n_real)
        diff = real_coord[np.newaxis, :, :] - real_coord[start:stop, np.newaxis, :]

        d2 = _rounded_displacements(diff, lattice)
        rows = np.arange(stop - start, dtype=np.int64)
        d2[rows, start + rows] = np.inf
        minimum = min(minimum, float(d2.min()))
        if shifts is not None and minimum > safe_d2:
            d2 = _refine_voronoi_d2(diff, d2, shifts)
            d2[rows, start + rows] = np.inf
            minimum = min(minimum, float(d2.min()))
        # A squared distance below threshold**2 can still round to the
        # threshold after the square root. Only the returned margin can
        # establish rejection before the remaining blocks are scanned.
        if minimum == 0.0 or (screened and math.sqrt(minimum) / threshold < 1.0):
            break

    return math.sqrt(minimum) / threshold


def compute_min_pair_margin_batch(
    coord: np.ndarray,
    box: np.ndarray | None,
    atype: np.ndarray,
    threshold: float,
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
    threshold : float
        Minimum separation in Å.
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
    boxes = None if box is None else np.asarray(box).reshape(-1, 9)
    if n_node is None:
        atype = np.asarray(atype).reshape(len(atype), -1)
        nframes, natoms = atype.shape
        coord = np.asarray(coord).reshape(nframes, natoms, 3)
        real = atype >= 0
        if natoms > 0 and real.all():
            _check_inputs(coord, boxes, threshold)
            return _scan_uniform(coord, threshold, boxes, screened)
        counts = real.sum(axis=1)
        positions = coord[real]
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
    _check_inputs(positions, boxes, threshold)
    return _scan_by_atom_count(positions, threshold, boxes, counts, screened)


def _scan_by_atom_count(
    positions: np.ndarray,
    threshold: float,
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
    threshold : float
        Minimum separation in Å.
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
                    threshold,
                    None if cell is None or not cell.any() else cell,
                    screened,
                )
            continue
        nodes = offsets[rows][:, np.newaxis] + np.arange(size, dtype=np.int64)
        margins[rows] = _scan_uniform(
            positions[nodes], threshold, block_boxes, screened
        )
    return margins


def _scan_uniform(
    coord: np.ndarray,
    threshold: float,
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
    threshold : float
        Minimum separation in Å.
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
        return _min_pair_margin_block(coord, threshold, None, screened)
    periodic = ~np.all(boxes == 0.0, axis=1)
    if periodic.all():
        return _min_pair_margin_block(coord, threshold, boxes, screened)
    margins = np.empty(nframes, dtype=np.float64)
    if periodic.any():
        margins[periodic] = _min_pair_margin_block(
            coord[periodic], threshold, boxes[periodic], screened
        )
    margins[~periodic] = _min_pair_margin_block(
        coord[~periodic], threshold, None, screened
    )
    return margins


def _min_pair_margin_block(
    coord: np.ndarray,
    threshold: float,
    box: np.ndarray | None,
    screened: bool = False,
) -> np.ndarray:
    """Minimum pair margin of frames of equal atom count.

    The separation along the ordering axis bounds the distance from below.
    Increasing the neighbor offset extends every atom's window monotonically.
    With periodic cells, the scan is cyclic and reaches each pair from both
    ends, so the shorter advance is always considered.
    """
    nframes, natoms = coord.shape[:2]
    if natoms < 2:
        return np.full(nframes, np.inf, dtype=np.float64)

    coord = np.ascontiguousarray(coord, dtype=np.float64)
    check_shifts: np.ndarray | None = None
    shifts_all: np.ndarray | None = None
    safe_d2: np.ndarray | None = None
    if box is None:
        # Open boundaries: the order follows a Cartesian axis and a separation
        # along it is already a distance.
        spacing = np.ones((nframes, 3), dtype=np.float64)
        extent = np.ptp(coord, axis=1)
    else:
        cell = reduce_cells(np.asarray(box, dtype=np.float64))
        inverse = inverse_cell(cell)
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
    cutoff_sq = threshold * threshold
    if box is not None:
        projection[:, natoms:] += 1.0
        gram = np.matmul(cell, np.swapaxes(cell, -1, -2))
        non_ortho = (
            (gram[:, 0, 1] != 0.0) | (gram[:, 0, 2] != 0.0) | (gram[:, 1, 2] != 0.0)
        )
        safe_d2 = 0.25 * spacing.min(axis=1) ** 2 * (1.0 - 1e-12)
        check_shifts = non_ortho & (safe_d2 < cutoff_sq) if screened else non_ortho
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
        lattice = None if box is None else (cell[active], inverse[active])
        d2 = _rounded_displacements(diff, lattice)
        minima[active] = np.minimum(minima[active], d2.min(axis=1))
        if shifts_all is not None:
            assert check_shifts is not None and safe_d2 is not None
            refine_local = np.flatnonzero(
                check_shifts[active] & (minima[active] > safe_d2[active])
            )
            if refine_local.size:
                refine_frames = active[refine_local]
                refined_d2 = _refine_voronoi_d2(
                    diff[refine_local], d2[refine_local], shifts_all[refine_frames]
                )
                minima[refine_frames] = np.minimum(
                    minima[refine_frames], refined_d2.min(axis=1)
                )

        advance = projection[active, partner] - projection[active, head]
        reach = advance.min(axis=1) * spacing[active, axis]
        if screened:
            # Stop on a proven violation or when every remaining window
            # starts at or beyond the threshold.
            settled = (np.sqrt(minima[active]) / threshold < 1.0) | (reach >= threshold)
        else:
            settled = reach**2 >= minima[active]
        active = active[~settled]
        shift += 1
    return np.sqrt(minima) / threshold


def assign_pair_margin(
    batch: dict[str, Any],
    requirement: DataRequirementItem,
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
        float(requirement.default),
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
