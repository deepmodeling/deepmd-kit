# SPDX-License-Identifier: LGPL-3.0-or-later
"""Periodic six-atom water case for the SE-A deployment.

Coordinates and box limits are in angstroms. Type indices start at one
with oxygen first.
"""

import numpy as np

BOX = np.array([0, 13, 0, 13, 0, 13, 0, 0, 0])
COORD = np.array(
    [
        [12.83, 2.56, 2.18],
        [12.09, 2.87, 2.74],
        [0.25, 3.32, 1.68],
        [3.36, 3.00, 1.81],
        [3.51, 2.51, 2.60],
        [4.27, 3.22, 1.56],
    ]
)
TYPE_OH = np.array([1, 2, 2, 1, 2, 2])

DEFAULT_FPARAM = 0.25852028


def water_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return batched coordinates, zero-based types and the flattened cell."""
    from deepmd.dpmodel.definition.precision import (
        GLOBAL_NP_FLOAT_PRECISION,
    )

    coords = COORD[None].astype(GLOBAL_NP_FLOAT_PRECISION)
    atype = (TYPE_OH[None] - 1).astype(np.int32)
    box = np.diag(BOX[1:6:2]).astype(GLOBAL_NP_FLOAT_PRECISION).reshape(1, 9)
    return coords, atype, box


def six_atom_inputs() -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return the six-atom coordinates, periodic cell and binary type indices."""
    # The host uses lower and upper box limits and one-based atom types.
    lengths = BOX[1:6:2] - BOX[:6:2]
    cell = np.diag(lengths).astype(np.float64)
    return COORD.flatten(), cell.ravel(), (TYPE_OH - 1).tolist()


def six_atom_spins() -> np.ndarray:
    """Return the moments on the two magnetic sites of the six-atom system."""
    spin = np.zeros((6, 3), dtype=np.float64)
    spin[0] = [0.13, 0.02, 0.03]
    spin[3] = [0.14, 0.10, 0.12]
    return spin.ravel()


def oxygen_inputs() -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray, np.ndarray]:
    """Assign oxygen and the same frame and atomic parameter to every site."""
    coord, cell, types = six_atom_inputs()
    count = len(types)
    fparam = np.array([DEFAULT_FPARAM])
    return coord, cell, [0] * count, fparam, np.full(count, DEFAULT_FPARAM)
