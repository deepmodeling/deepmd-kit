# SPDX-License-Identifier: LGPL-3.0-or-later
"""Periodic lattice validation, reduction and coordinate transformations."""

import array_api_compat
import numpy as np

from deepmd.atomistic.quantities import (
    Array,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_check_all,
    xp_stop_gradient,
)


def cell_cofactors(cell: Array) -> tuple[Array, Array]:
    """Return doubled cofactors and determinant for the row-vector inverse."""
    xp = array_api_compat.array_namespace(cell)
    left = xp.roll(cell, -1, axis=-2)
    right = xp.roll(cell, 1, axis=-2)
    # Antisymmetrization cancels a fused multiply-add residual when the
    # products agree. The factor of two cancels in the signed volume.
    normals = xp.linalg.cross(left, right) - xp.linalg.cross(right, left)
    volume = xp.sum(cell[..., 0, :] * normals[..., 0, :], axis=-1)
    return normals, volume


def resolved_cells(cells: Array, reciprocal: bool, *, extended: bool = False) -> Array:
    """Test lattices with shape (frames, 3, 3) without a device sync.

    Recheck unresolved determinants from the original host inputs with
    extended precision. The result must remain resolvable in the arithmetic
    used to compute the inverse, including fused or unfused products.
    """
    xp = array_api_compat.array_namespace(cells)
    dtype = xp.float32 if cells.dtype == xp.float32 else xp.float64
    work = xp.astype(cells, xp.longdouble if extended else xp.float64, copy=False)
    # Independent binary scaling preserves orientation and relative volume.
    # All six products then have magnitude at most one.
    _, exponent = xp.frexp(xp.max(xp.abs(work), axis=-1, keepdims=True))
    scaled = xp.ldexp(work, -exponent)
    a, b, c = scaled[:, 0], scaled[:, 1], scaled[:, 2]
    terms = (
        a[:, 0] * b[:, 1] * c[:, 2],
        a[:, 1] * b[:, 2] * c[:, 0],
        a[:, 2] * b[:, 0] * c[:, 1],
        -a[:, 0] * b[:, 2] * c[:, 1],
        -a[:, 1] * b[:, 0] * c[:, 2],
        -a[:, 2] * b[:, 1] * c[:, 0],
    )
    determinant = terms[0]
    magnitude = abs(determinant)
    for term in terms[1:]:
        determinant = determinant + term
        magnitude = magnitude + abs(term)
    # Two multiplications and at most five additions give an 8u bound
    # including rounding of the absolute sum, with u = eps / 2. A normal
    # lower bound on the sum also covers underflow in individual products.
    info = xp.finfo(dtype)
    error = 4 * info.eps * magnitude
    resolved = xp.isfinite(determinant) & (
        abs(determinant) > error + xp.finfo(work.dtype).smallest_normal
    )
    if reciprocal:
        lengths = xp.linalg.vector_norm(scaled, axis=-1)
        resolved = resolved & (abs(determinant) > 1e-6 * xp.prod(lengths, axis=-1))
    # With row exponents at most k in magnitude and |D| >= 2^-k,
    # the volume is at least 2^-4k. Each inverse entry is bounded
    # by 2^(2k+1) since each scaled minor has magnitude at most two.
    if not extended:
        limit = 31 if dtype == xp.float32 else 255
        regular = xp.all(abs(exponent) <= limit, axis=(-1, -2))
        return resolved & regular & (abs(determinant) >= 2.0**-limit)
    # The high-precision sign alone does not guarantee that the unscaled
    # inverse used for wrapping has a representable denominator.
    normals, volume = cell_cofactors(cells.astype(dtype, copy=False))
    resolved &= np.isfinite(volume) & (volume != 0)
    divisor = np.where(resolved, volume, 1.0)
    return resolved & np.isfinite(normals / divisor[:, None, None]).all(axis=(1, 2))


def valid_cells(cell: np.ndarray, *, reciprocal: bool = False) -> np.ndarray:
    """Return one validity flag per row-vector lattice, in input frame order.

    A reciprocal-space sum additionally requires a relative volume above
    1e-6. Uncertain determinants are reevaluated from the original entries
    in extended precision where available.
    """
    cells = np.asarray(cell).reshape(-1, 3, 3)
    with np.errstate(invalid="ignore", under="ignore", over="ignore"):
        valid = resolved_cells(cells, reciprocal)
        if not valid.all():
            valid[~valid] = resolved_cells(cells[~valid], reciprocal, extended=True)
    return valid


def validate_cells(cell: Array, *, reciprocal: bool = False) -> None:
    """Reject the first unresolved periodic cell before any geometry operation."""
    if array_api_compat.is_torch_array(cell):
        from torch._subclasses.fake_tensor import (
            is_fake,
        )

        # A traced program receives concrete cells through the deployment
        # input boundary. Fake tensors carry no lattice values to inspect.
        if is_fake(cell):
            return
        cell = cell.detach()
        if cell.is_cuda and resolved_cells(cell.reshape(-1, 3, 3), reciprocal).all():
            return
        cell = cell.cpu().numpy()
    valid = valid_cells(cell, reciprocal=reciprocal)
    if not valid.all():
        frame = int(np.argmin(valid))
        reason = (
            "nonfinite or nearly singular"
            if reciprocal
            else "not finite and invertible"
        )
        raise ValueError(f"The periodic cell in frame {frame} is {reason}")


def check_periodic_cells(box: Array) -> np.ndarray:
    """Return host lattices with finite entries and relative volume above 1e-6.

    Relative volume is the absolute determinant divided by the product of
    the three lattice vector lengths.
    """
    cells = np.asarray(to_numpy_array(box), dtype=np.float64).reshape(-1, 3, 3)
    validate_cells(cells, reciprocal=True)
    return cells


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


#: Conservative bound for integer lattice coefficients in float64.
_MAX_EXACT_FLOAT64_INT = float(1 << 52)


def reduce_cells(cells: Array) -> Array:
    """Apply unimodular 3D Minkowski lattice reduction without reordering axes.

    Each step adds integer multiples of lattice vectors while keeping the
    transformation determinant equal to ``+1``, so the periodic lattice and
    handedness are preserved exactly. Orthogonal cells are returned unchanged.
    Computations run internally in ``float64`` to avoid cancellation on sheared
    ``float32`` cells, and run without host synchronization on accelerators.

    Parameters
    ----------
    cells : Array
        Row-vector cell matrices with shape ``(nframes, 3, 3)`` or
        ``(nframes, 9)``, in Å.

    Returns
    -------
    Array
        Reduced cell matrices with shape ``(nframes, 3, 3)`` in the input
        namespace, device, and dtype.
    """
    xp = array_api_compat.array_namespace(cells)
    orig_dtype = cells.dtype
    device = array_api_compat.device(cells)
    is_cpu = array_api_compat.is_numpy_array(cells) or (
        array_api_compat.is_torch_array(cells) and device.type == "cpu"
    )
    max_iter = 128 if is_cpu else 24

    b = xp.astype(xp.reshape(cells, (-1, 3, 3)), xp.float64, copy=True)
    b0, b1, b2 = b[:, 0, :], b[:, 1, :], b[:, 2, :]
    zero = xp.zeros((b.shape[0], 1), dtype=xp.float64, device=device)
    one = xp.ones((b.shape[0], 1), dtype=xp.float64, device=device)

    def _reduce_pair(a: Array, c: Array) -> tuple[Array, Array, Array]:
        na = xp.sum(a * a, axis=-1, keepdims=True)
        nc = xp.sum(c * c, axis=-1, keepdims=True)
        dot = xp.sum(a * c, axis=-1, keepdims=True)
        a_shorter = na <= nc
        denom = xp.where(a_shorter, na, nc)
        safe = xp.where(denom > 0.0, denom, one)
        ratio = xp.where(denom > 0.0, dot / safe, zero)
        valid = xp.isfinite(ratio) & (xp.abs(ratio) <= _MAX_EXACT_FLOAT64_INT)
        mu = xp.where(valid, xp.round(ratio), zero)
        # Evaluate ||v - mu * u||^2 - ||v||^2 directly to avoid cancellation
        # when ||v|| >> ||u||.
        delta = mu * (mu * denom - 2.0 * dot)
        improve = (mu != 0.0) & (delta < -1e-13 * (mu * mu * denom))
        return (
            xp.where((~a_shorter) & improve, a - mu * c, a),
            xp.where(a_shorter & improve, c - mu * a, c),
            improve,
        )

    for _ in range(max_iter):
        b0, b1, imp01 = _reduce_pair(b0, b1)
        b0, b2, imp02 = _reduce_pair(b0, b2)
        b1, b2, imp12 = _reduce_pair(b1, b2)

        # In 3D, a pairwise-reduced basis is Minkowski-reduced once no sign
        # combination b0 +/- b1 +/- b2 strictly shortens the longest vector.
        n0 = xp.sum(b0 * b0, axis=-1, keepdims=True)
        n1 = xp.sum(b1 * b1, axis=-1, keepdims=True)
        n2 = xp.sum(b2 * b2, axis=-1, keepdims=True)
        g01 = xp.sum(b0 * b1, axis=-1, keepdims=True)
        g02 = xp.sum(b0 * b2, axis=-1, keepdims=True)
        g12 = xp.sum(b1 * b2, axis=-1, keepdims=True)

        best_c, s1, s2 = g01 + g02 + g12, one, one
        for cand, k1, k2 in (
            (g01 - g02 - g12, one, -one),
            (-g01 + g02 - g12, -one, one),
            (-g01 - g02 + g12, -one, -one),
        ):
            take = cand < best_c
            best_c = xp.where(take, cand, best_c)
            s1 = xp.where(take, k1, s1)
            s2 = xp.where(take, k2, s2)

        is0 = (n0 >= n1) & (n0 >= n2)
        is1 = (~is0) & (n1 >= n2)
        is2 = (~is0) & (~is1)
        other_sum = xp.where(is0, n1 + n2, xp.where(is1, n0 + n2, n0 + n1))
        imp3 = (
            (n0 > 0.0)
            & (n1 > 0.0)
            & (n2 > 0.0)
            & (other_sum + 2.0 * best_c < -1e-13 * other_sum)
        )
        comb = b0 + s1 * b1 + s2 * b2
        # Multiplying by the sign of the replaced row keeps det(U) == +1.
        b0 = xp.where(imp3 & is0, comb, b0)
        b1 = xp.where(imp3 & is1, s1 * comb, b1)
        b2 = xp.where(imp3 & is2, s2 * comb, b2)
        if is_cpu and not bool(xp.any(imp01 | imp02 | imp12 | imp3)):
            break

    reduced = xp.stack((b0, b1, b2), axis=1)
    return reduced if orig_dtype == xp.float64 else xp.astype(reduced, orig_dtype)
