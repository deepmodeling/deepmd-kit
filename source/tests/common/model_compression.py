# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared water geometry and numerical checks for frozen model compression."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np
from ase import (
    Atoms,
)

if TYPE_CHECKING:
    from deepmd.calculator import (
        DP,
    )
    from deepmd.infer.deep_eval import (
        DeepEval,
    )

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
ATYPE = (0, 1, 1, 0, 1, 1)
BOX = np.eye(3) * 13.0
LARGE_BOX = np.diag([19.0, 13.0, 13.0])


def assert_compression_outputs(
    original: DeepEval,
    compressed: DeepEval,
    box: np.ndarray | None,
    nframes: int,
    atomic: bool,
    places: int,
    *,
    coords: np.ndarray = COORD,
    atype: tuple[int, ...] = ATYPE,
) -> None:
    """Compare the shapes and values of all requested energy model outputs."""
    positions = np.tile(coords.ravel(), nframes)
    cells = None if box is None else np.tile(box.ravel(), nframes)
    reference = original.eval(positions, cells, list(atype), atomic=atomic)
    actual = compressed.eval(positions, cells, list(atype), atomic=atomic)
    natoms = len(atype)
    shapes = [(nframes, 1), (nframes, natoms, 3), (nframes, 9)]
    if atomic:
        shapes.extend([(nframes, natoms, 1), (nframes, natoms, 9)])
    for ref, out, shape in zip(reference, actual, shapes, strict=True):
        assert ref.shape == out.shape == shape
        np.testing.assert_almost_equal(ref, out, decimal=places)


def assert_compression_ase(
    original: DP, compressed: DP, cell: np.ndarray, places: int
) -> None:
    """Check that ASE energies and forces agree for the two calculators."""
    water = Atoms(
        "OHHOHH", positions=COORD.copy(), cell=cell.copy(), calculator=original
    )
    energy = water.get_potential_energy()
    forces = water.get_forces()
    water.calc = compressed
    np.testing.assert_almost_equal(water.get_potential_energy(), energy, decimal=places)
    np.testing.assert_almost_equal(water.get_forces(), forces, decimal=places)
