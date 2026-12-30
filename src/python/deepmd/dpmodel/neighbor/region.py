# SPDX-License-Identifier: LGPL-3.0-or-later
import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
)


def inverse_cell(cell: Array) -> Array:
    """Invert row-vector lattices without synchronizing accelerator work."""
    xp = array_api_compat.array_namespace(cell)
    if array_api_compat.is_torch_array(cell):
        return xp.linalg.inv_ex(cell, check_errors=cell.device.type == "cpu").inverse
    return xp.linalg.inv(cell)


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
    return coord @ inverse_cell(cell)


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


def image_order(shifts: Array) -> Array:
    """Order lexicographically listed lattice shifts by integer shell.

    A stable sort preserves axis order within each shell, independently of
    the lattice metric. The zero shift precedes every periodic image.
    """
    xp = array_api_compat.array_namespace(shifts)
    return xp.argsort(xp.sum(shifts * shifts, axis=-1), stable=True)


def cell_indices(coord: Array, inverse: Array) -> Array:
    """Return integer cell offsets of Cartesian points in the input precision.

    The coordinates have shape (..., N, 3) and the inverse lattice has
    shape (..., 3, 3). On a face, roundoff in the fractional dot product
    must not turn a local atom into an image. Only the cell assignment is
    rounded. Subtracting the whole translation preserves pair distances.
    """
    xp = array_api_compat.array_namespace(coord, inverse)
    fractional = coord @ inverse
    nearest = xp.round(fractional)
    # A column norm also covers roundoff in a nominally zero inverse
    # component. The bound scales with the position, not the cutoff.
    scale = xp.sum(xp.abs(coord), axis=-1, keepdims=True) * xp.max(
        xp.abs(inverse), axis=-2, keepdims=True
    )
    error = 8 * xp.finfo(fractional.dtype).eps * scale
    return xp.where(
        xp.abs(fractional - nearest) <= error, nearest, xp.floor(fractional)
    )


def normalize_coord(
    coord: Array,
    cell: Array,
    *,
    inverse: Array | None = None,
) -> Array:
    """Wrap Cartesian coordinates by whole lattice translations.

    In-cell positions retain their exact values. A round trip through
    fractional coordinates can change which image wins a distance tie.

    Parameters
    ----------
    coord : Array
        Cartesian positions with shape (..., N, 3).
    cell : Array
        Row-vector lattices with shape (..., 3, 3).
    inverse : Array, optional
        Inverse lattices shared with the image search.

    Returns
    -------
    Array
        Wrapped positions with the shape of the input coordinates.
    """
    if inverse is None:
        inverse = inverse_cell(cell)
    return coord - cell_indices(coord, inverse) @ cell


def to_face_distance(
    cell: Array,
) -> Array:
    """Compute the perpendicular distances between opposite cell faces.

    Parameters
    ----------
    cell : Array
        Cell vectors with shape (..., 3, 3), stored as rows.

    Returns
    -------
    Array
        Distances with shape (..., 3). Each component is the height
        above the face spanned by the other two lattice vectors.
    """
    xp = array_api_compat.array_namespace(cell)
    cshape = cell.shape
    dist = b_to_face_distance(xp.reshape(cell, (-1, 3, 3)))
    return xp.reshape(dist, tuple(list(cshape[:-2]) + [3]))  # noqa:RUF005


def b_to_face_distance(cell: Array) -> Array:
    xp = array_api_compat.array_namespace(cell)
    volume = xp.abs(xp.linalg.det(cell))
    c_yz = xp.linalg.cross(cell[:, 1, ...], cell[:, 2, ...], axis=-1)
    _h2yz = volume / xp.linalg.vector_norm(c_yz, axis=-1)
    c_zx = xp.linalg.cross(cell[:, 2, ...], cell[:, 0, ...], axis=-1)
    _h2zx = volume / xp.linalg.vector_norm(c_zx, axis=-1)
    c_xy = xp.linalg.cross(cell[:, 0, ...], cell[:, 1, ...], axis=-1)
    _h2xy = volume / xp.linalg.vector_norm(c_xy, axis=-1)
    return xp.stack([_h2yz, _h2zx, _h2xy], axis=1)
