# SPDX-License-Identifier: LGPL-3.0-or-later
"""Normalize frame axes and conditions before batching."""

from __future__ import (
    annotations,
)

import math

import numpy as np

from deepmd.dpmodel.conditions import (
    frame_parameter_rows,
    matches_atom_layout,
)

_INT32_MIN = np.iinfo(np.int32).min


def _validate_periodic_cells(cells: np.ndarray) -> None:
    """Reject non-real, nonfinite, or singular periodic lattice matrices.

    Each 3x3 lattice matrix must be invertible in double precision with a
    finite, strictly positive volume and finite, nonzero perpendicular face
    heights. No arbitrary skew threshold is imposed, so valid oblique cells
    remain accepted while singular, nonfinite, overflowing, or underflowing
    cells fail consistently at the host boundary.
    """
    if cells.dtype.kind not in "iuf":
        raise ValueError("Periodic cells must contain real numbers.")
    if cells.shape[0] == 1:
        # Avoid per-call NumPy temporary allocations on the single-frame MD hot path.
        vals = [float(v) for v in cells[0].ravel().tolist()]
        if all(map(math.isfinite, vals)):
            a0, a1, a2, b0, b1, b2, c0, c1, c2 = vals
            n0x = b1 * c2 - b2 * c1
            n0y = b2 * c0 - b0 * c2
            n0z = b0 * c1 - b1 * c0
            n1x = c1 * a2 - c2 * a1
            n1y = c2 * a0 - c0 * a2
            n1z = c0 * a1 - c1 * a0
            n2x = a1 * b2 - a2 * b1
            n2y = a2 * b0 - a0 * b2
            n2z = a0 * b1 - a1 * b0
            vol = abs(a0 * n0x + a1 * n0y + a2 * n0z)
            if math.isfinite(vol) and vol > 0.0:
                inv = 1.0 / vol
                ok = True
                for nx, ny, nz in (
                    (n0x, n0y, n0z),
                    (n1x, n1y, n1z),
                    (n2x, n2y, n2z),
                ):
                    gx, gy, gz = nx * inv, ny * inv, nz * inv
                    norm2 = gx * gx + gy * gy + gz * gz
                    if not (0.0 < norm2 < math.inf):
                        ok = False
                        break
                if ok:
                    return
        raise ValueError(
            "The periodic cell in frame 0 is nonfinite or singular. Check "
            "the three lattice vectors, or pass None for a nonperiodic system."
        )
    box = np.asarray(cells, dtype=np.float64)
    finite = np.isfinite(box).all(axis=(1, 2))
    valid = finite
    if finite.all():
        a, b, c = box[:, 0], box[:, 1], box[:, 2]
        with np.errstate(
            over="ignore", under="ignore", invalid="ignore", divide="ignore"
        ):
            n0 = np.cross(b, c)
            n1 = np.cross(c, a)
            n2 = np.cross(a, b)
            vol = np.abs(np.einsum("ij,ij->i", a, n0))
            valid = np.isfinite(vol) & (vol > 0.0)
            if valid.all():
                inv = 1.0 / vol[:, None]
                for normal in (n0, n1, n2):
                    g = normal * inv
                    norm2 = (g * g).sum(axis=-1)
                    valid &= np.isfinite(norm2) & (norm2 > 0.0)
    if not valid.all():
        frame = int(np.argmin(valid))
        raise ValueError(
            f"The periodic cell in frame {frame} is nonfinite or singular. Check "
            "the three lattice vectors, or pass None for a nonperiodic system."
        )


def _frame_vectors(
    values: np.ndarray, name: str, rows: int, nframes: int | None = None
) -> np.ndarray:
    """Accept flat vectors, three-column rows or complete frames."""
    array = np.asarray(values)
    if nframes is None:
        if rows:
            nframes = array.size // (3 * rows)
        else:
            nframes = array.shape[0] if array.ndim else 0
    shape = (nframes, rows, 3)
    if array.shape == shape:
        return array
    if matches_atom_layout(array.shape, (nframes, rows), 3):
        return array.reshape(shape)
    raise ValueError(f"Expected {name} with shape {shape}, got {array.shape}.")


def standardize_geometry(
    coords: np.ndarray,
    cells: np.ndarray | None,
    atom_types: np.ndarray | list[int],
    ntypes: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Bind the atom and frame axes without reinterpreting an explicit frame.

    Negative types denote padding. A shared type row remains one-dimensional
    so the batcher only slices frame-dependent rows.
    """
    types = np.asarray(atom_types)
    if types.ndim not in (1, 2):
        raise ValueError(f"Expected one or more rows of atom types, got {types.shape}.")
    natoms = types.shape[-1]
    positions = _frame_vectors(coords, "coordinates", natoms)
    nframes = positions.shape[0]
    if nframes == 0:
        raise ValueError("Inference requires at least one frame, got 0")
    if types.shape == (1, natoms):
        types = types[0]
    if types.ndim == 2 and types.shape[0] != nframes:
        raise ValueError(
            f"Expected one shared type row or {nframes} rows with {natoms} "
            f"atom types, got shape {types.shape}."
        )
    # Test the original values before narrowing. A wrapped positive index
    # can otherwise select a different element or become padding.
    if types.size and not (
        types.dtype.kind in "iuf"
        and types.max() < ntypes
        and (types.dtype == np.int32 or types.min().item() >= _INT32_MIN)
    ):
        raise ValueError(
            f"Expected int32 atom types in [0, {ntypes}) or negative padding."
        )
    # Graph searches already consume int64 indices. Preserve either native
    # index width through host batching to avoid narrowing and widening again.
    indices = types if types.dtype == np.int64 else types.astype(np.int32, copy=False)
    if types.dtype.kind == "f" and not np.array_equal(indices, types):
        raise ValueError("Atom types must be integer indices.")
    if cells is not None:
        cells = _frame_vectors(cells, "cells", 3, nframes)
        _validate_periodic_cells(cells)
    return positions, cells, indices


def standardize_spin(
    spin: np.ndarray | None, nframes: int, natoms: int, *, required: bool
) -> np.ndarray | None:
    """Restore the frame axis of flattened magnetic moments before batching."""
    if spin is None:
        if required:
            raise ValueError("spin must be provided when evaluating a spin model")
        return None
    if not required:
        raise ValueError("This model does not accept spin vectors.")
    return _frame_vectors(spin, "spin", natoms, nframes)


def frame_types(atype: np.ndarray, nframes: int) -> np.ndarray:
    """Materialize shared species only for the current batch."""
    if atype.ndim == 2:
        return atype
    row = atype.reshape(1, -1)
    return row if nframes == 1 else row.repeat(nframes, axis=0)


def standard_grid(
    grid: np.ndarray | None,
    nframes: int,
    *,
    required: bool = True,
) -> np.ndarray | None:
    """Give grid points an explicit frame axis before slicing into batches."""
    if grid is None:
        if required:
            raise ValueError("This model requires grid coordinates for each frame.")
        return None
    if not required:
        raise ValueError("This model does not accept grid coordinates.")
    grid = np.asarray(grid)
    if grid.ndim == 2:
        if nframes != 1:
            raise ValueError(
                f"grid of shape {grid.shape} is ambiguous for {nframes} "
                "frames; pass grid with shape (nframes, ngrid, 3)"
            )
        grid = grid[None, ...]
    if grid.ndim != 3 or grid.shape[-1] != 3:
        raise ValueError(f"grid must have shape (nframes, ngrid, 3), got {grid.shape}")
    if grid.shape[0] != nframes:
        raise ValueError(f"grid has {grid.shape[0]} frames but coord has {nframes}")
    if grid.shape[1] == 0:
        raise ValueError("grid must contain at least one point per frame")
    return grid


def standardize_fparam_aparam(
    fparam: np.ndarray | list | None,
    aparam: np.ndarray | list | None,
    nframes: int,
    natoms: int,
    dim_fparam: int,
    dim_aparam: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Normalize documented parameter shorthand to frame-major arrays.

    Bind explicit axes before automatic batching. A flat vector can omit
    all axes. A matrix of atomic parameters can group values by frame
    or by atom. Read-only broadcast views defer copies to the current batch.

    Parameters
    ----------
    fparam : np.ndarray or list or None
        Frame parameters in full ``(nframes, dim_fparam)`` form or shared
        ``(dim_fparam,)`` shorthand.
    aparam : np.ndarray or list or None
        Atomic parameters in full ``(nframes, natoms, dim_aparam)`` form,
        shared-per-atom ``(natoms, dim_aparam)`` shorthand, or shared-for-all
        ``(dim_aparam,)`` shorthand.
    nframes : int
        Number of input frames.
    natoms : int
        Number of atoms in each frame.
    dim_fparam : int
        Number of frame-parameter components.
    dim_aparam : int
        Number of atomic-parameter components.

    Returns
    -------
    normalized_fparam : np.ndarray or None
        Frame parameters with shape ``(nframes, dim_fparam)`` when provided.
    normalized_aparam : np.ndarray or None
        Atomic parameters with shape ``(nframes, natoms, dim_aparam)`` when
        provided.

    Raises
    ------
    ValueError
        If frame or atomic parameters are supplied to a model with zero width
        for that parameter.
    RuntimeError
        If a supplied parameter array cannot match any documented shorthand
        or full frame layout.
    """
    if fparam is not None:
        values = np.asarray(fparam)
        fparam = frame_parameter_rows(values, nframes, dim_fparam)
        if fparam is None:
            raise RuntimeError(
                f"Expected {dim_fparam} shared fparam values or frame "
                f"parameters with shape {(nframes, dim_fparam)}, got shape {values.shape}."
            )
    if aparam is None:
        return fparam, None
    if dim_aparam <= 0:
        raise ValueError("This model does not accept atomic parameters.")
    aparam = np.asarray(aparam)
    atom_shape = (nframes, natoms, dim_aparam)
    if aparam.shape == atom_shape:
        return fparam, aparam
    per_frame = natoms * dim_aparam
    if matches_atom_layout(aparam.shape, (nframes, natoms), dim_aparam):
        aparam = aparam.reshape(atom_shape)
    elif aparam.shape in (
        (1, natoms, dim_aparam),
        (natoms, dim_aparam),
        (1, per_frame),
        (per_frame,),
    ):
        aparam = np.broadcast_to(aparam.reshape(natoms, dim_aparam), atom_shape)
    elif aparam.shape in ((1, dim_aparam), (1, 1, dim_aparam)) or (
        aparam.ndim <= 1 and aparam.size == dim_aparam
    ):
        aparam = np.broadcast_to(aparam, atom_shape)
    else:
        raise RuntimeError(
            f"Expected {dim_aparam} shared aparam values, per-atom values "
            f"with shape {(natoms, dim_aparam)} or per-frame values "
            f"with shape {atom_shape}, got shape {aparam.shape}."
        )
    return fparam, aparam
