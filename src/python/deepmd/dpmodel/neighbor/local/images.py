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
    # A narrowing cast before the reduction can turn an oversized reach
    # negative and let a smaller frame hide it.
    reach = xp.ceil(xp.max(extent, axis=0))
    fits = (reach >= 0) & (reach < float(2**63))
    bounds = xp.astype(xp.where(fits, reach, 0.0), xp.int64)
    return xp.where(fits, bounds, 2**63 - 1)


def image_bounds(cell: Array, rcut: float) -> Array:
    """Bound translations on each lattice axis across all frames of a batch."""
    xp = array_api_compat.array_namespace(cell)
    cell = xp.reshape(cell, (-1, 3, 3))
    if cell.shape[0] == 0:
        return xp.zeros((3,), dtype=xp.int64, device=array_api_compat.device(cell))
    return image_reach(rcut / to_face_distance(cell))
