# SPDX-License-Identifier: LGPL-3.0-or-later
import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
)


def phys2inter(
    coord: Array,
    cell: Array,
) -> Array:
    """Convert physical coordinates to internal(direct) coordinates.

    Parameters
    ----------
    coord : Array
        physical coordinates of shape [*, na, 3].
    cell : Array
        simulation cell tensor of shape [*, 3, 3].

    Returns
    -------
    inter_coord: Array
        the internal coordinates

    """
    xp = array_api_compat.array_namespace(coord, cell)
    rec_cell = xp.linalg.inv(cell)
    return xp.matmul(coord, rec_cell)


def inter2phys(
    coord: Array,
    cell: Array,
) -> Array:
    """Convert internal(direct) coordinates to physical coordinates.

    Parameters
    ----------
    coord : Array
        internal coordinates of shape [*, na, 3].
    cell : Array
        simulation cell tensor of shape [*, 3, 3].

    Returns
    -------
    phys_coord: Array
        the physical coordinates

    """
    xp = array_api_compat.array_namespace(coord, cell)
    return xp.matmul(coord, cell)


def normalize_coord(
    coord: Array,
    cell: Array,
) -> Array:
    """Apply PBC according to the atomic coordinates.

    Parameters
    ----------
    coord : Array
        original coordinates of shape [*, na, 3].
    cell : Array
        simulation cell shape [*, 3, 3].

    Returns
    -------
    wrapped_coord: Array
        wrapped coordinates of shape [*, na, 3].

    """
    xp = array_api_compat.array_namespace(coord, cell)
    icoord = phys2inter(coord, cell)
    icoord = xp.remainder(
        icoord, xp.ones((), dtype=icoord.dtype, device=array_api_compat.device(icoord))
    )
    return inter2phys(icoord, cell)


def to_face_distance(
    cell: Array,
) -> Array:
    """Compute the to-face-distance of the simulation cell.

    Parameters
    ----------
    cell : Array
        simulation cell tensor of shape [*, 3, 3].

    Returns
    -------
    dist: Array
        the to face distances of shape [*, 3]

    """
    xp = array_api_compat.array_namespace(cell)
    cshape = cell.shape
    dist = b_to_face_distance(xp.reshape(cell, (-1, 3, 3)))
    return xp.reshape(dist, tuple(list(cshape[:-2]) + [3]))  # noqa:RUF005


def b_to_face_distance(cell: Array) -> Array:
    xp = array_api_compat.array_namespace(cell)
    # The cell volume must be positive regardless of the handedness of the
    # lattice vectors; a left-handed cell has a negative determinant.
    volume = xp.abs(xp.linalg.det(cell))
    c_yz = xp.linalg.cross(cell[:, 1, ...], cell[:, 2, ...], axis=-1)
    _h2yz = volume / xp.linalg.vector_norm(c_yz, axis=-1)
    c_zx = xp.linalg.cross(cell[:, 2, ...], cell[:, 0, ...], axis=-1)
    _h2zx = volume / xp.linalg.vector_norm(c_zx, axis=-1)
    c_xy = xp.linalg.cross(cell[:, 0, ...], cell[:, 1, ...], axis=-1)
    _h2xy = volume / xp.linalg.vector_norm(c_xy, axis=-1)
    return xp.stack([_h2yz, _h2zx, _h2xy], axis=1)
