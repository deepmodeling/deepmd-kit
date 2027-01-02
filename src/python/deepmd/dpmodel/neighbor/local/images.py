# SPDX-License-Identifier: LGPL-3.0-or-later
"""Lattice image bounds and ordering for physical neighborhoods."""

import array_api_compat

from deepmd.atomistic.cell import (
    to_face_distance,
)
from deepmd.tensors.array_api import (
    Array,
)


def image_order(shifts: Array) -> Array:
    """Order lexicographically listed lattice shifts by integer shell.

    A stable sort preserves axis order within each shell, independently of
    the lattice metric. The zero shift precedes every periodic image.
    """
    xp = array_api_compat.array_namespace(shifts)
    return xp.argsort(xp.sum(shifts * shifts, axis=-1), stable=True)


def image_reach(extent: Array) -> Array:
    """Round per-frame fractional extents to one integer reach per axis.

    The largest reach covers all representable shifts on that axis. External
    candidates use int64 shifts without enumerating the image table.
    """
    xp = array_api_compat.array_namespace(extent)
    return _integer_bounds(xp.max(extent, axis=0))


def _integer_bounds(extent: Array) -> Array:
    """Round each fractional extent up without overflowing the shift dtype."""
    xp = array_api_compat.array_namespace(extent)
    # Saturate before narrowing so an oversized reach cannot wrap negative.
    reach = xp.ceil(extent)
    fits = (reach >= 0) & (reach < float(2**63))
    bounds = xp.astype(xp.where(fits, reach, 0.0), xp.int64)
    return xp.where(fits, bounds, 2**63 - 1)


def frame_image_bounds(
    cell: Array, rcut: float, *, fractional_span: Array | None = None
) -> Array:
    """Return physical shift limits with shape (nf, 3), independent of batching."""
    xp = array_api_compat.array_namespace(cell)
    cells = xp.astype(xp.reshape(cell, (-1, 3, 3)), xp.float64, copy=False)
    height = to_face_distance(cells)
    # Scalar division can multiply by a rounded reciprocal, promoting an
    # integer quotient to the next shell before the ceiling operation.
    extent = xp.full_like(height, rcut) / height
    if fractional_span is not None:
        extent = extent + fractional_span
    return _integer_bounds(extent)


def image_bounds(cell: Array, rcut: float) -> Array:
    """Bound the shared image table for a batch of cells."""
    return batch_image_bounds(frame_image_bounds(cell, rcut))


def batch_image_bounds(bounds: Array) -> Array:
    """Return the allocation extent for a table shared by all frames."""
    xp = array_api_compat.array_namespace(bounds)
    if bounds.shape[0] == 0:
        return xp.zeros((3,), dtype=xp.int64, device=bounds.device)
    return xp.max(bounds, axis=0)


def image_mask(shifts: Array, bounds: Array) -> Array:
    """Restrict a batch-wide image table to each frame's physical shell."""
    xp = array_api_compat.array_namespace(shifts)
    return xp.all(xp.abs(shifts)[None, :, :] <= bounds[:, None, :], axis=-1)
