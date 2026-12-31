# SPDX-License-Identifier: LGPL-3.0-or-later
"""Normalize frame axes and conditions before batching."""

from __future__ import (
    annotations,
)

from typing import (
    NamedTuple,
)

import numpy as np

_INT32_MIN = np.iinfo(np.int32).min


class InputVersions(NamedTuple):
    """Identify immutable host snapshots by identity.

    Replace a snapshot when its values change. A missing version asks
    the search or replay cache to compare values on every submission.
    """

    types_version: object | None = None
    cell_version: object | None = None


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
    positions = np.asarray(coords)
    if positions.ndim == 3:
        if positions.shape[1:] != (natoms, 3):
            raise ValueError(
                f"Expected coordinates with shape (nframes, {natoms}, 3), "
                f"got {positions.shape}."
            )
        nframes = positions.shape[0]
    elif positions.ndim in (1, 2):
        # Flat positions omit one or both of the frame and atom axes.
        nframes = positions.size // (3 * natoms) if natoms else positions.shape[0]
        if positions.size != nframes * natoms * 3:
            raise ValueError(
                f"Cannot reshape {positions.size} coordinates for {natoms} atoms."
            )
        positions = positions.reshape(nframes, natoms, 3)
    else:
        raise ValueError(
            f"Expected flat or frame-major coordinates, got {positions.shape}."
        )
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
        cells = np.asarray(cells).reshape(nframes, 3, 3)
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
    spin = np.asarray(spin)
    shape = (nframes, natoms, 3)
    if spin.size != nframes * natoms * 3 or (spin.ndim == 3 and spin.shape != shape):
        raise ValueError(f"Expected spin with shape {shape}, got {spin.shape}.")
    return spin.reshape(shape)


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
        if dim_fparam <= 0:
            raise ValueError("This model does not accept frame parameters.")
        fparam = np.asarray(fparam)
        frame_shape = (nframes, dim_fparam)
        if fparam.shape != frame_shape:
            if fparam.ndim <= 1 and fparam.size == nframes * dim_fparam:
                fparam = fparam.reshape(frame_shape)
            elif fparam.shape == (1, dim_fparam) or (
                fparam.ndim <= 1 and fparam.size == dim_fparam
            ):
                fparam = np.broadcast_to(fparam, frame_shape)
            else:
                raise RuntimeError(
                    f"Expected {dim_fparam} shared fparam values or frame "
                    f"parameters with shape {frame_shape}, got shape {fparam.shape}."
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
    if aparam.shape in (
        (nframes, per_frame),
        (nframes * natoms, dim_aparam),
        (nframes * per_frame,),
    ):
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
