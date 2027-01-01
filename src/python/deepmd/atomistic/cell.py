# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical admissibility of periodic lattice vectors."""

import array_api_compat
import numpy as np

from deepmd.quantities import (
    Array,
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
