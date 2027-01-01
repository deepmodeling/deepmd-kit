# SPDX-License-Identifier: LGPL-3.0-or-later
"""NiO systems for short-range deployment and domain decomposition tests.

Nickel carries spin. Nonzero input moments on oxygen probe the model's
type mask in both periodic and isolated systems.
"""

import numpy as np

from tests.cases.data import (
    water,
)

NATOMS = 6
ATYPES = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)  # Ni, Ni, Ni, O, O, O
COORDS = np.array(
    [
        [1.0, 1.0, 1.0],
        [3.2, 1.4, 1.1],
        [1.3, 1.8, 1.0],
        [0.4, 1.2, 1.6],
        [3.6, 2.0, 1.3],
        [3.4, 0.7, 1.7],
    ],
    dtype=np.float64,
).reshape(1, NATOMS, 3)
CELL = (np.eye(3, dtype=np.float64) * 6.0).reshape(1, 9)
SPINS = np.array(
    [
        [0.11, 0.05, -0.02],
        [-0.07, 0.09, 0.03],
        [0.02, -0.06, 0.08],
        [0.01, -0.01, 0.02],
        [-0.02, 0.03, -0.01],
        [0.015, 0.02, -0.03],
    ],
    dtype=np.float64,
).reshape(1, NATOMS, 3)

# A 0.9 Å Ni-Ni pair activates both analytical repulsion and magnetic forces.
ZBL_COORDS = COORDS.copy()
ZBL_COORDS[0, 1] = [1.9, 1.0, 1.0]


def four_sites() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return coordinates, spins and zero-based types for two Ni and two O."""
    coord = water.COORD[[0, 1, 4, 5]]
    spin = np.zeros_like(coord)
    spin[:2, 2] = 1.2737
    return coord, spin, np.array([0, 0, 1, 1], dtype=np.int32)


def system(coord: np.ndarray, *, spin: bool = True) -> dict[str, np.ndarray]:
    """Return the six-site input fields consumed by the native clients."""
    fields = {"coord": coord, "atype": ATYPES, "box": CELL}
    if spin:
        fields["spin"] = SPINS
    return fields
