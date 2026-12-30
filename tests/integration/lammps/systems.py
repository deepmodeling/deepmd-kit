# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical inputs and LAMMPS files in atom ID order."""

from pathlib import (
    Path,
)

import numpy as np
from numpy.typing import (
    ArrayLike,
)

from ...cases.data import (
    water,
)
from . import (
    constants,
)

# Four physical atoms in the virtual-spin NiO reference system.
NIO_COORD = water.COORD[[0, 1, 4, 5]]
NIO_SPIN = np.array([[0, 0, 1.2737], [0, 0, 1.2737], [0, 0, 0], [0, 0, 0]])
NIO_TYPES = np.array([1, 1, 2, 2])

# Three Ni sites with independent moments and three nonmagnetic O sites.
MAGNETIC_COORD = np.array(
    [
        [1.0, 1.0, 1.0],
        [3.2, 1.4, 1.1],
        [1.3, 1.8, 1.0],
        [0.4, 1.2, 1.6],
        [3.6, 2.0, 1.3],
        [3.4, 0.7, 1.7],
    ]
)

ZBL_COORD = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.9, 1.0, 1.0],
        [1.3, 1.8, 1.0],
        [0.4, 1.2, 1.6],
        [3.6, 2.0, 1.3],
        [3.4, 0.7, 1.7],
    ]
)
ZBL_TYPES = np.array([1, 1, 1, 2, 2, 2])


def write_lmp_data(
    box: ArrayLike,
    coord: np.ndarray,
    type_list: ArrayLike,
    file_name: Path,
    *,
    spin: np.ndarray | None = None,
    migrating_atom: int | None = None,
) -> None:
    """Write a restricted triclinic cell and atomic or spin coordinates."""
    cell = np.asarray(box)
    types = np.asarray(type_list)
    rows = coord
    if spin is not None:
        # LAMMPS stores a direction and a magnitude separately. The direction
        # of a zero moment is arbitrary and must not introduce NaNs.
        norm = np.linalg.norm(spin, axis=1, keepdims=True)
        direction = np.divide(spin, norm, out=np.ones_like(spin), where=norm != 0)
        rows = np.column_stack((coord, direction, norm))

    with file_name.open("w") as stream:
        stream.write("# DeePMD LAMMPS test system\n")
        stream.write(f"{len(coord)} atoms\n{types.max()} atom types\n")
        for axis, (lo, hi) in zip("xyz", cell[:6].reshape(3, 2), strict=True):
            stream.write(f"{lo:.10e} {hi:.10e} {axis}lo {axis}hi\n")
        stream.write(
            f"{cell[6]:.10e} {cell[7]:.10e} {cell[8]:.10e} xy xz yz\n\nAtoms\n\n"
        )
        for index, (atype, row) in enumerate(zip(types, rows, strict=True), start=1):
            values = " ".join(f"{value:.10e}" for value in row)
            stream.write(f"{index} {atype} {values}\n")
        stream.write("\n")
        if migrating_atom is not None:
            # One atom crosses an x slab at 150 Å/ps between neighbor builds.
            stream.write("Velocities\n\n")
            for atom in range(1, len(coord) + 1):
                speed = 150.0 if atom == migrating_atom else 0.0
                stream.write(f"{atom} {speed} 0 0\n")


def write_magnetic_data(
    path: Path,
    box: np.ndarray,
    coord: np.ndarray,
    *,
    magnitude: float = 0.0,
    migrating_atom: int | None = None,
) -> None:
    """Set the first Ni moment along an off-axis direction, keeping the others fixed."""
    spin = np.zeros((6, 3))
    spin[0] = magnitude * np.array([2.0, -1.0, 2.0]) / 3.0
    spin[1] = [-0.07, 0.09, 0.03]
    spin[2] = [0.02, -0.06, 0.08]
    write_lmp_data(
        box, coord, [1, 1, 1, 2, 2, 2], path, spin=spin, migrating_atom=migrating_atom
    )


def write_water(directory: Path, *, extra_type: bool) -> dict[str, Path]:
    """Write the two water molecules with each type order and distance unit."""
    data = directory / "water.lmp"
    reversed_types = directory / "water_ho.lmp"
    si = directory / "water.si"
    coord, oh, ho = water.COORD, water.TYPE_OH, 3 - water.TYPE_OH
    if extra_type:
        # An unmapped third type just 0.1 Å from oxygen must contribute nothing.
        coord = np.vstack([coord, [3.46, 3.00, 1.81]])
        oh, ho = np.append(oh, 3), np.append(ho, 3)
    write_lmp_data(water.BOX, coord, oh, data)
    write_lmp_data(water.BOX, coord, ho, reversed_types)
    write_lmp_data(
        water.BOX * constants.dist_metal2si, coord * constants.dist_metal2si, oh, si
    )
    return {"metal": data, "real": data, "type-map": reversed_types, "si": si}
