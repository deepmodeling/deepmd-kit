# SPDX-License-Identifier: LGPL-3.0-or-later
import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    to_numpy_array,
    xp_take_rows,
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
    """Convert Cartesian coordinates to fractional coordinates.

    Positions have shape (..., na, 3). Lattice vectors are the rows of
    the cell with shape (..., 3, 3).
    """
    return coord @ inverse_cell(cell)


def inter2phys(
    coord: Array,
    cell: Array,
) -> Array:
    """Convert fractional coordinates to Cartesian coordinates.

    Positions have shape (..., na, 3). Lattice vectors are the rows of
    the cell with shape (..., 3, 3).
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
    # A masked atom may have a nonfinite placeholder coordinate. Its
    # discrete offset must be finite for zero cell gradients to stay zero.
    # The Cartesian input retains any nonfinite value on a real atom.
    if array_api_compat.is_torch_array(coord):
        coord = xp.nan_to_num(coord, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        coord = xp.where(xp.isfinite(coord), coord, xp.zeros_like(coord))
    fractional = coord @ inverse
    nearest = xp.round(fractional)
    # Near a face, allow roundoff from the fractional dot product.
    # Cap the tolerance at half the significant bits in a unit interval
    # so distant translations cannot snap interior points to a face.
    eps = xp.finfo(fractional.dtype).eps
    scale = xp.sum(xp.abs(coord), axis=-1, keepdims=True) * xp.max(
        xp.abs(inverse), axis=-2, keepdims=True
    )
    error = xp.clip(8 * eps * scale, max=eps**0.5)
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
    xp = array_api_compat.array_namespace(coord, cell)
    # The integer translation can be many orders of magnitude larger
    # than the residual position retained in the input precision.
    value = xp.astype(coord, xp.float64, copy=False)
    if cell.dtype != xp.float64:
        cell = xp.astype(cell, xp.float64)
        inverse = None
    if inverse is None:
        inverse = inverse_cell(cell)
    wrapped = value - cell_indices(value, inverse) @ cell
    return xp.astype(wrapped, coord.dtype, copy=False)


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
    volume = cell_volume(cell)
    heights = []
    for i, j in ((1, 2), (2, 0), (0, 1)):
        normal = xp.linalg.cross(cell[..., i, :], cell[..., j, :], axis=-1)
        heights.append(volume / xp.linalg.vector_norm(normal, axis=-1))
    return xp.stack(heights, axis=-1)


def cell_volume(cell: Array) -> Array:
    """Return absolute scalar triple products for cells with shape (..., 3, 3)."""
    if array_api_compat.is_torch_array(cell):
        a, b, c = cell.unbind(-2)
        return (a * b.cross(c, dim=-1)).sum(-1).abs()
    xp = array_api_compat.array_namespace(cell)
    a, b, c = xp.unstack(cell, axis=-2)
    return xp.abs(xp.sum(a * xp.linalg.cross(b, c), axis=-1))


def image_bounds(cell: Array, rcut: float) -> Array:
    """Bound translations on each lattice axis across all frames of a batch."""
    xp = array_api_compat.array_namespace(cell)
    heights = to_face_distance(xp.reshape(cell, (-1, 3, 3)))
    return xp.max(xp.astype(xp.ceil(rcut / heights), xp.int64), axis=0)


def image_shifts(bounds: Array) -> Array:
    """Enumerate integer translations in shell order with lexicographic ties."""
    xp = array_api_compat.array_namespace(bounds)
    device = array_api_compat.device(bounds)
    # The grid shape requires host integers. Read all three bounds together.
    limits = to_numpy_array(bounds).tolist()
    axes = [xp.arange(-b, b + 1, dtype=xp.int64, device=device) for b in limits]
    shifts = xp.reshape(xp.stack(xp.meshgrid(*axes, indexing="ij"), axis=-1), (-1, 3))
    return xp_take_rows(shifts, image_order(shifts))
