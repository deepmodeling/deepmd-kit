# SPDX-License-Identifier: LGPL-3.0-or-later
"""Normalize host arrays before splitting a prediction into batches."""

import numpy as np


def count_atoms_frames(
    coords: np.ndarray,
    atom_types: np.ndarray | list[int],
) -> tuple[int, int]:
    """Count sites and frames without materializing a coordinate matrix."""
    natoms = np.asarray(atom_types).shape[-1]
    if natoms == 0:
        if coords.size:
            raise ValueError("Nonempty coordinates require atom types")
        frames = coords.shape[0]
    else:
        frames, remainder = divmod(coords.size, 3 * natoms)
        if remainder:
            raise ValueError(
                f"Cannot reshape {coords.size} coordinates for {natoms} atoms"
            )
    if frames == 0:
        raise ValueError("Inference requires at least one frame, got 0")
    return natoms, frames


def frame_types(atype: np.ndarray, nframes: int) -> np.ndarray:
    """Materialize shared species only for the current batch."""
    if atype.ndim == 2:
        return atype
    row = atype.reshape(1, -1)
    return row if nframes == 1 else np.tile(row, (nframes, 1))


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

    This normalization must happen before automatic batching. In particular,
    an ``(natoms, dim_aparam)`` shared atomic parameter has an atom axis first;
    a batcher would otherwise mistake that axis for frames and slice it.
    Read-only broadcast views defer any storage copies to the current batch.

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
    """
    if fparam is not None:
        fparam = np.asarray(fparam)
        if fparam.size == nframes * dim_fparam:
            fparam = fparam.reshape(nframes, dim_fparam)
        elif fparam.size == dim_fparam:
            fparam = np.broadcast_to(
                fparam.reshape(1, dim_fparam), (nframes, dim_fparam)
            )
        else:
            raise RuntimeError(
                "got wrong size of frame param, should be either "
                f"{nframes} x {dim_fparam} or {dim_fparam}"
            )
    if aparam is not None:
        aparam = np.asarray(aparam)
        if aparam.size == nframes * natoms * dim_aparam:
            aparam = aparam.reshape(nframes, natoms, dim_aparam)
        elif aparam.size == natoms * dim_aparam:
            aparam = np.broadcast_to(
                aparam.reshape(1, natoms, dim_aparam), (nframes, natoms, dim_aparam)
            )
        elif aparam.size == dim_aparam:
            aparam = np.broadcast_to(
                aparam.reshape(1, 1, dim_aparam), (nframes, natoms, dim_aparam)
            )
        else:
            raise RuntimeError(
                "got wrong size of atomic param, should be either "
                f"{nframes} x {natoms} x {dim_aparam} or "
                f"{natoms} x {dim_aparam} or {dim_aparam}"
            )
    return fparam, aparam
