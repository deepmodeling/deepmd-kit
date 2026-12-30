# SPDX-License-Identifier: LGPL-3.0-or-later
"""LAMMPS setup and comparisons in the public DeepPot output convention."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest
from lammps import lammps as Lammps

from . import (
    constants,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


def run_pressure(lmp: Lammps) -> np.ndarray:
    """Run zero steps and return the six pressure components."""
    lmp.command("run 0")
    return np.array(
        [lmp.get_thermo(key) for key in ("pxx", "pyy", "pzz", "pxy", "pxz", "pyz")]
    )


def atomic_lammps_commands(
    data_file: Path,
    units: str = "metal",
    *,
    boundary: str = "p p p",
    atom_map: str | None = None,
    masses: tuple[float, ...] = (16, 2),
) -> list[str]:
    """Build the initial atomic system in the selected LAMMPS units."""
    if units not in {"metal", "real", "si"}:
        raise ValueError("units should be metal, real, or si")

    commands = [f"units {units}", f"boundary {boundary}", "atom_style atomic"]
    if atom_map is not None and atom_map != "no":
        commands.append(f"atom_modify map {atom_map}")
    commands.extend(
        [
            "neighbor 2.0e-10 bin" if units == "si" else "neighbor 2.0 bin",
            "neigh_modify every 10 delay 0 check no",
            f"read_data {data_file.resolve()}",
        ]
    )
    for atom_type, mass in enumerate(masses, start=1):
        if units == "si":
            commands.append(f"mass {atom_type} {mass * constants.mass_metal2si:.10e}")
        else:
            commands.append(f"mass {atom_type} {mass:g}")
    timestep = {"metal": 0.0005, "real": 0.5, "si": 5e-16}[units]
    commands.extend([f"timestep {timestep}", "fix 1 all nve"])
    return commands


WATER_UNITS = {
    "metal": (1.0, 1.0, constants.nktv2p),
    "real": (
        constants.ener_metal2real,
        constants.force_metal2real,
        constants.nktv2p_real,
    ),
    "si": (constants.ener_metal2si, constants.force_metal2si, None),
}

# DeepPot row-major indices in LAMMPS centroid/stress/atom column order.
CENTROID_ORDER = (0, 4, 8, 3, 6, 7, 1, 2, 5)
CENTROID_COMMANDS = [
    "compute v all centroid/stress/atom NULL pair",
    "compute total all reduce sum c_v[1]",
    "thermo_style custom step pe c_total",
]


def check_water_outputs(
    lmp: Lammps,
    reference: dict[str, np.ndarray],
    units: str,
    *,
    centroid: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compare energy and ID-ordered atomic outputs on the current frame."""
    energy_scale, force_scale, pressure_scale = WATER_UNITS[units]
    energy = lmp.get_thermo("pe")
    ids = np.array(lmp.numpy.extract_atom("id")[: lmp.get_natoms()])
    forces = np.array(lmp.gather_atoms("f", 1, 3))
    # The absolute tolerance is expressed in metal units for SI quantities.
    assert energy == pytest.approx(
        reference["expected_e"].sum() * energy_scale,
        rel=1e-6,
        abs=1e-12 * min(1.0, energy_scale),
    )
    assert forces == pytest.approx(
        reference["expected_f"].reshape(-1) * force_scale,
        rel=1e-6,
        abs=1e-12 * min(1.0, force_scale),
    )
    if centroid:
        # LAMMPS centroid stress has the opposite sign to the DeepPot virial.
        stress = np.array(lmp.gather("c_v", 1, 9)).reshape(-1, 9)
        virial = reference["expected_v"].reshape(-1, 9)[:, CENTROID_ORDER]
        assert -stress / pressure_scale == pytest.approx(
            virial * energy_scale, rel=1e-6, abs=1e-12
        )
    return energy, ids, forces


def check_water(
    data_file: Path,
    model: Path,
    reference: dict[str, np.ndarray],
    *,
    units: str = "metal",
    coeff: str = "* *",
    boundary: str = "p p p",
    atom_map: str | None = "yes",
    masses: tuple[float, ...] = (16, 2),
    centroid: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Check initial water outputs and advance one step with the same model."""
    centroid = centroid and WATER_UNITS[units][2] is not None and coeff == "* *"
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(
            atomic_lammps_commands(
                data_file, units, boundary=boundary, atom_map=atom_map, masses=masses
            )
        )
        lmp.command(f"pair_style deepmd {model.resolve()}")
        lmp.command(f"pair_coeff {coeff}")
        if centroid:
            lmp.commands_list(CENTROID_COMMANDS)
        lmp.command("run 0")
        output = check_water_outputs(lmp, reference, units, centroid=centroid)
        lmp.command("run 1")
        return output


def deviation_row(
    forces: np.ndarray,
    virials: np.ndarray,
    *,
    magnetic: np.ndarray | None = None,
    mode: str = "absolute",
    atomic: bool = True,
) -> np.ndarray:
    """Build the deviation columns from separate evaluations in metal units.

    Force vectors have shape (models, atoms, 3). The total virial has shape
    (models, 9) and is normalized by the number of atoms. Relative deviations
    use the selected field's mean plus the test offset of one in model units.
    """

    def vector_deviation(values: np.ndarray) -> np.ndarray:
        deviation = np.linalg.norm(values.std(axis=0), axis=1)
        if mode == "relative":
            deviation /= np.linalg.norm(values.mean(axis=0), axis=1) + 1.0
        return deviation

    per_atom = virials / forces.shape[1]
    tensor = per_atom.std(axis=0)
    if mode == "relative_v":
        tensor /= np.abs(per_atom.mean(axis=0)) + 1.0
    force = vector_deviation(forces)
    row = [
        tensor.max(),
        tensor.min(),
        np.sqrt(np.mean(tensor**2)),
        force.max(),
        force.min(),
        force.mean(),
    ]
    if magnetic is not None:
        field = vector_deviation(magnetic)
        row.extend([field.max(), field.min(), field.mean()])
    if atomic:
        row.extend(force)
    return np.array(row)
