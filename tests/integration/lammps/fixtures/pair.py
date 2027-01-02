# SPDX-License-Identifier: LGPL-3.0-or-later
"""LAMMPS setup and comparisons in the model output convention."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest
from lammps import lammps as Lammps

from tests.integration.lammps.fixtures import (
    constants,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


def run_pressure(lmp: Lammps) -> np.ndarray:
    """Run zero steps and return the six pressure components."""
    lmp.command("run 0")
    pressure = np.array(
        [lmp.get_thermo(key) for key in ("pxx", "pyy", "pzz", "pxy", "pxz", "pyz")]
    )
    assert np.isfinite(pressure).all(), pressure
    return pressure


def atomic_lammps_commands(
    data_file: Path,
    units: str = "metal",
    *,
    boundary: str = "p p p",
    atom_map: str | None = None,
    masses: tuple[float, ...] = (16, 2),
    neigh_every: int = 10,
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
            f"neigh_modify every {neigh_every} delay 0 check no",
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
    "metal": (1.0, 1.0),
    "real": (constants.ener_metal2real, constants.force_metal2real),
    "si": (constants.ener_metal2si, constants.force_metal2si),
}

# Model row-major indices in LAMMPS centroid/stress/atom column order.
CENTROID_ORDER = (0, 4, 8, 3, 6, 7, 1, 2, 5)
CENTROID_COMMANDS = [
    "compute v all centroid/stress/atom NULL pair",
    "compute total all reduce sum c_v[1]",
    "thermo_style custom step pe c_total",
]


def gather(lmp: Lammps, name: str, columns: int) -> np.ndarray:
    """Gather one array collectively in atom ID order on every rank."""
    return np.array(lmp.gather(name, 1, columns)).reshape(-1, columns)


def centroid_virials(lmp: Lammps, compute: str = "c_v") -> np.ndarray:
    """Convert negative centroid stress times volume to virials in LAMMPS energy units."""
    return -gather(lmp, compute, 9) / lmp.extract_global("nktv2p")


def spin_tallies(lmp: Lammps) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect atomic energies, pair pressure and atomic virials in metal units."""
    lmp.commands_list(
        [
            "compute eatom all pe/atom pair",
            "compute p all pressure NULL pair",
            "compute v all centroid/stress/atom NULL pair",
            "compute totals all reduce sum c_eatom c_v[1]",
            "thermo_style custom step pe c_totals[1] c_totals[2] c_p[*]",
            "run 0",
        ]
    )
    pressure = lmp.numpy.extract_compute("p", 0, 1)[:6] / constants.nktv2p
    return gather(lmp, "c_eatom", 1)[:, 0], pressure, centroid_virials(lmp)


def check_water_outputs(
    lmp: Lammps,
    reference: dict[str, np.ndarray],
    units: str,
    *,
    centroid: bool,
) -> tuple[float, np.ndarray]:
    """Compare energy and ID-ordered atomic outputs on the current frame."""
    energy_scale, force_scale = WATER_UNITS[units]
    energy = lmp.get_thermo("pe")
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
        virial = reference["expected_v"].reshape(-1, 9)[:, CENTROID_ORDER]
        assert centroid_virials(lmp) / energy_scale == pytest.approx(
            virial, rel=1e-6, abs=1e-12
        )
    return energy, forces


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
) -> tuple[float, np.ndarray]:
    """Check initial water outputs and advance one step with the same model."""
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


def deviation_option(units: str, mode: str) -> str:
    """Express a relative deviation offset of one model unit in LAMMPS units."""
    energy, force = WATER_UNITS[units]
    return {
        "absolute": "",
        "relative": f"relative {force}",
        "relative_v": f"relative_v {energy}",
    }[mode]


def read_deviation(output: Path, units: str, mode: str) -> np.ndarray:
    """Convert absolute columns to model units and retain dimensionless ratios."""
    energy, force = WATER_UNITS[units]
    rows = np.loadtxt(output, ndmin=2)
    assert rows.shape[0] == 1, rows
    values = rows[0, 1:]
    if mode != "relative_v":
        values[0] /= energy
    if mode != "relative":
        values[1:] /= force
    return values


def vector_deviation(values: np.ndarray, *, relative: bool = False) -> np.ndarray:
    """Return the norm of the component standard deviations for each atom."""
    deviation = np.linalg.norm(values.std(axis=0), axis=1)
    if relative:
        deviation /= np.linalg.norm(values.mean(axis=0), axis=1) + 1.0
    return deviation


def deviation_statistics(
    forces: np.ndarray, virials: np.ndarray, *, mode: str = "absolute"
) -> tuple[np.ndarray, np.ndarray]:
    """Return the virial norm, force statistics and the individual force deviations.

    Forces have shape (models, atoms, 3) and total virials have shape (models, 9).
    Virial deviations are normalized by the number of atoms.
    """
    force = vector_deviation(forces, relative=mode == "relative")
    per_atom = virials / forces.shape[1]
    # Frobenius norm of the population standard deviations over all nine
    # components. The relative denominator uses the mean tensor's norm.
    virial = np.linalg.norm(per_atom.std(axis=0))
    if mode == "relative_v":
        virial /= np.linalg.norm(per_atom.mean(axis=0)) + 1.0
    statistics = np.array([virial, force.max(), force.min(), force.mean()])
    return statistics, force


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
    statistics, force = deviation_statistics(forces, virials, mode=mode)
    columns = [statistics]
    if magnetic is not None:
        field = vector_deviation(magnetic, relative=mode == "relative")
        columns.append(np.array([field.max(), field.min(), field.mean()]))
    if atomic:
        columns.append(force)
    return np.concatenate(columns)
