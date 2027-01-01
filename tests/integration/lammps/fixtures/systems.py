# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical inputs and LAMMPS files in atom ID order."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
from numpy.typing import (
    ArrayLike,
)

from tests.cases.data import (
    nio,
    water,
)
from tests.integration.lammps.fixtures import (
    constants,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)

# Four physical atoms in the virtual-spin NiO reference system.
NIO_COORD, NIO_SPIN, _NIO_TYPES = nio.four_sites()
NIO_TYPES = _NIO_TYPES + 1


def write_lmp_data(
    box: ArrayLike,
    coord: np.ndarray,
    type_list: ArrayLike,
    file_name: Path,
    *,
    spin: np.ndarray | None = None,
    migrating_atom: int | None = None,
) -> None:
    """Write an orthogonal or restricted triclinic cell and atomic or spin coordinates."""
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
            stream.write(f"{lo:.17g} {hi:.17g} {axis}lo {axis}hi\n")
        if np.any(cell[6:]):
            stream.write(f"{cell[6]:.17g} {cell[7]:.17g} {cell[8]:.17g} xy xz yz\n")
        stream.write("\nAtoms\n\n")
        for index, (atype, row) in enumerate(zip(types, rows, strict=True), start=1):
            values = " ".join(f"{value:.17g}" for value in row)
            stream.write(f"{index} {atype} {values}\n")
        stream.write("\n")
        if migrating_atom is not None:
            # One atom crosses an x slab at 150 Å/ps between neighbor builds.
            stream.write("Velocities\n\n")
            for atom in range(1, len(coord) + 1):
                speed = 150.0 if atom == migrating_atom else 0.0
                stream.write(f"{atom} {speed} 0 0\n")


def _moments(magnitude: float) -> np.ndarray:
    spin = nio.SPINS[0].copy()
    spin[nio.ATYPES == 1] = 0
    spin[0] = magnitude * np.array([2.0, -1.0, 2.0]) / 3.0
    return spin


def magnetic_system(
    magnitude: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Place magnetic NiO across the boundary of two 7 Å domains."""
    box = np.eye(3) * 14.0
    coord = nio.COORDS[0] + np.array([4.5, 3.0, 3.0])
    return box, coord, nio.ATYPES.copy(), _moments(magnitude)


def write_magnetic_data(
    path: Path,
    box: np.ndarray,
    coord: np.ndarray,
    *,
    magnitude: float = 0.0,
    migrating_atom: int | None = None,
) -> None:
    """Set the first Ni moment along an off-axis direction, keeping the others fixed."""
    spin = _moments(magnitude)
    write_lmp_data(
        box, coord, nio.ATYPES + 1, path, spin=spin, migrating_atom=migrating_atom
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


def write_migrating_lattice(
    path: Path, reference: Path, *, vacuum: float = 0.0, virtual: bool = False
) -> None:
    """Move atom 10 across the x-domain boundary at step two."""
    system = read_expected_ref(reference)["system"]
    lx, ly, lz = np.diag(system["box"].reshape(3, 3))
    box = [0, lx + vacuum, 0, ly, 0, lz, 0, 0, 0]
    coord = system["coord"].reshape(-1, 3)
    coord[9, 0] = lx / 2 - 0.1
    types = system["atype"].astype(int) + 1
    if virtual:
        # Interleave omitted owners and ghost images. Atom 10 remains real.
        types[::5] = 3
    spin = system["spin"].reshape(-1, 3) if "spin" in system else None
    write_lmp_data(box, coord, types, path, spin=spin, migrating_atom=10)


@pytest.fixture(scope="module")
def water_data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Two water molecules with one O-H bond across the periodic seam."""
    return write_water(tmp_path_factory.mktemp("water"), extra_type=False)


@pytest.fixture(scope="module")
def oxygen_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the six oxygen sites used by the parameterized models."""
    path = tmp_path_factory.mktemp("oxygen") / "data.lmp"
    write_lmp_data(water.BOX, water.COORD, np.ones(len(water.COORD), dtype=int), path)
    return path
