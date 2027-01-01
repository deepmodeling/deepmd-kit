# SPDX-License-Identifier: LGPL-3.0-or-later
import array_api_compat

from deepmd.atomistic.cell import (
    cell_cofactors,
)
from deepmd.dpmodel.array_api import (
    Array,
    to_numpy_array,
    xp_check_all,
    xp_stop_gradient,
    xp_take_rows,
)


def inverse_cell(cell: Array) -> Array:
    """Return reciprocal vectors as columns for cells with shape (..., 3, 3).

    A translation parallel to a face has zero projection on its normal.
    A linear solve can leave a residual even when the two products in
    the corresponding minor are equal.
    """
    xp = array_api_compat.array_namespace(cell)
    normals, volume = cell_cofactors(cell)
    if str(array_api_compat.device(cell)) == "cpu":
        xp_check_all(volume != 0, "A periodic cell must have nonzero volume.")
    return xp.matrix_transpose(normals) / volume[..., None, None]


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


def image_translations(shifts: Array, cells: Array) -> Array:
    """Translate lattice shifts by the corresponding row-vector cells.

    Shifts with shape (..., 3) and cells with shape (..., 3, 3) broadcast
    over their leading dimensions. Ranked searches require the same rounding
    for an image in a dense table and in a sparse list of candidates. PyTorch
    matrix products can accumulate differently for these two batch layouts.
    """
    xp = array_api_compat.array_namespace(shifts, cells)
    shifts = xp.astype(shifts, cells.dtype, copy=False)
    if array_api_compat.is_torch_array(cells):
        x, y, z = shifts[..., None].unbind(-2)
        a, b, c = cells.unbind(-2)
        return xp.addcmul(xp.addcmul(x * a, y, b), z, c)
    return xp.matmul(shifts[..., None, :], cells)[..., 0, :]


def image_order(shifts: Array) -> Array:
    """Order lexicographically listed lattice shifts by integer shell.

    A stable sort preserves axis order within each shell, independently of
    the lattice metric. The zero shift precedes every periodic image.
    """
    xp = array_api_compat.array_namespace(shifts)
    return xp.argsort(xp.sum(shifts * shifts, axis=-1), stable=True)


def cell_indices(coord: Array, cell: Array, *, inverse: Array | None = None) -> Array:
    """Return integer cell offsets of Cartesian points in the input precision.

    The positions have shape (..., N, 3) and row-vector cells have shape
    (..., 3, 3). The offset is locally constant. Only the subsequent
    translation depends continuously on the cell.
    """
    xp = array_api_compat.array_namespace(coord, cell)
    coord = xp_stop_gradient(coord)
    cell = xp_stop_gradient(cell)
    inverse = inverse_cell(cell) if inverse is None else xp_stop_gradient(inverse)
    # A masked atom may have a nonfinite placeholder coordinate. Its
    # discrete offset must be finite for zero cell gradients to stay zero.
    # The Cartesian input retains any nonfinite value on a real atom.
    if array_api_compat.is_torch_array(coord):
        coord = xp.nan_to_num(coord, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        coord = xp.where(xp.isfinite(coord), coord, xp.zeros_like(coord))
    # For face k, subtract the nearest integer multiple of lattice vector
    # k before projecting onto its reciprocal normal. The rounding bound
    # then covers cancellation between skew components without snapping a
    # representable point just inside an orthogonal face onto the face.
    nearest = xp.round(coord @ inverse)
    residual = coord[..., None, :] - nearest[..., None] * cell[..., None, :, :]
    terms = residual * xp.matrix_transpose(inverse)[..., None, :, :]
    distance = xp.sum(terms, axis=-1)
    scale = xp.sum(xp.abs(terms), axis=-1)
    eps = xp.finfo(distance.dtype).eps
    error = xp.clip(8 * eps * scale, max=eps**0.5)
    return nearest + xp.where(
        xp.abs(distance) <= error, xp.zeros_like(distance), xp.floor(distance)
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
    wrapped = value - cell_indices(value, cell, inverse=inverse) @ cell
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


def image_shifts(bounds: Array) -> Array:
    """Enumerate integer translations in shell order with lexicographic ties."""
    xp = array_api_compat.array_namespace(bounds)
    device = array_api_compat.device(bounds)
    # The portable stable sort uses signed 32-bit offsets for one segment.
    # Preserve invalid reaches as invalid widths even if doubling overflows.
    limit = 2**31 - 1
    lengths = 2 * xp.clip(bounds, min=-1, max=limit // 2 + 1) + 1
    message = "Periodic image table exceeds the signed 32-bit sort range"
    if array_api_compat.is_torch_array(bounds):
        import torch

        # Division bounds the product without overflowing it. Keep the
        # capacity check in the traced graph, before allocation. A symbolic
        # shape hint alone need not survive a second export of that graph.
        widths = lengths.tolist()
        for width in widths:
            torch._check(width >= 1, lambda: message)
            torch.ops.aten._assert_scalar.default(width <= limit, message)
            limit //= width
    else:
        widths = to_numpy_array(lengths).tolist()
        if min(widths) < 1 or widths[0] * widths[1] * widths[2] > limit:
            raise ValueError(message)
    axes = [xp.arange(w, dtype=xp.int64, device=device) - w // 2 for w in widths]
    shifts = xp.reshape(xp.stack(xp.meshgrid(*axes, indexing="ij"), axis=-1), (-1, 3))
    return xp_take_rows(shifts, image_order(shifts))
