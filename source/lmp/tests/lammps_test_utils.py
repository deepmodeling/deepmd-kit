# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared infrastructure for the LAMMPS Python tests.

Model paths, expected values, and scenario-specific assertions stay in their
test modules. This module owns setup that must remain identical across model
formats and backends, so changes to the LAMMPS test system have one source of
truth.
"""

from __future__ import (
    annotations,
)

import importlib.util
import os
import shutil
import signal
import subprocess as sp
import sys
import tempfile
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import constants
import numpy as np
import pytest
from write_lmp_data import (
    write_lmp_data,
)

if TYPE_CHECKING:
    from lammps import (
        PyLammps,
    )


def run_pressure(lmp: Any) -> np.ndarray:
    """Run zero steps and return the six pressure components."""
    lmp.command("run 0")
    return np.array(
        [lmp.get_thermo(key) for key in ("pxx", "pyy", "pzz", "pxy", "pxz", "pyz")]
    )


def require_backend(environment_variable: str, backend_name: str) -> None:
    """Skip the current module when its compiled backend is unavailable."""
    if os.environ.get(environment_variable, "1") != "1":
        pytest.skip(f"Skip test because {backend_name} support is not enabled.")


def remove_test_files(*paths: Path) -> None:
    """Remove generated test files, tolerating partial setup and prior cleanup."""
    for path in paths:
        path.unlink(missing_ok=True)


def write_water_data_variants(
    box: np.ndarray,
    coord: np.ndarray,
    type_oh: np.ndarray,
    type_ho: np.ndarray,
    data_file: Path,
    type_map_file: Path,
    si_file: Path,
) -> None:
    """Write the standard metal, type-map, and SI water test fixtures."""
    write_lmp_data(box, coord, type_oh, data_file)
    write_lmp_data(box, coord, type_ho, type_map_file)
    write_lmp_data(
        box * constants.dist_metal2si,
        coord * constants.dist_metal2si,
        type_oh,
        si_file,
    )


def atomic_lammps_commands(
    data_file: Path,
    units: str = "metal",
    *,
    boundary: str = "p p p",
    atom_map: str | None = None,
    masses: tuple[float, ...] = (16, 2),
) -> list[str]:
    """Build the atomic setup shared by the core and PyLammps interfaces."""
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


def make_atomic_lammps(
    data_file: Path,
    units: str = "metal",
    *,
    boundary: str = "p p p",
    atom_map: str | None = None,
    masses: tuple[float, ...] = (16, 2),
) -> PyLammps:
    """Create the standard two-type atomic LAMMPS test system.

    ``atom_map="no"`` deliberately omits ``atom_modify`` because LAMMPS
    rejects ``atom_modify map no``; this preserves the no-map failure-path
    tests used by the graph-model fixtures.
    """
    from lammps import (
        PyLammps,
    )

    commands = atomic_lammps_commands(
        data_file, units, boundary=boundary, atom_map=atom_map, masses=masses
    )
    lammps = PyLammps()
    lammps.lmp.commands_list(commands)
    return lammps


def make_spin_lammps(
    data_file: Path,
    units: str = "metal",
    *,
    boundary: str = "p p p",
) -> PyLammps:
    """Create the standard two-type DeepSpin LAMMPS test system."""
    from lammps import (
        PyLammps,
    )

    if units != "metal":
        raise ValueError("units for spin should be metal")

    lammps = PyLammps()
    lammps.units(units)
    lammps.boundary(boundary)
    lammps.atom_style("spin")
    lammps.neighbor("2.0 bin")
    lammps.neigh_modify("every 10 delay 0 check no")
    lammps.read_data(data_file.resolve())
    lammps.mass("1 58")
    lammps.mass("2 16")
    lammps.timestep(0.0005)
    lammps.fix("1 all nve")
    return lammps


def run_mpi_pair_runner(
    runner: Path,
    data_file: Path,
    model_file: Path,
    *,
    nprocs: int = 2,
    processors: str | None = None,
    extra_args: list[str] | None = None,
    runner_args: list[str] | None = None,
    output_columns: tuple[tuple[str, int], ...] = (("forces", 3), ("virials", 9)),
    capture: bool = False,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Invoke a DPA MPI runner and parse its energy/per-atom output.

    The runner output contract is one energy line followed by a rectangular
    per-atom table. ``output_columns`` names and slices that table while each
    model-specific wrapper retains its own defaults and explanatory docstring.

    If ``capture`` is true, skip parsing and return the subprocess result as
    ``{"returncode": int, "stdout": str, "stderr": str}``. ``timeout`` bounds
    the run in seconds, after which the launcher and its ranks are killed and
    ``subprocess.TimeoutExpired`` is raised; ``None`` leaves it unbounded.
    """
    with tempfile.NamedTemporaryFile(mode="r", suffix=".out", delete=False) as f:
        output_path = Path(f.name)
    try:
        argv = [
            "mpirun",
            "-n",
            str(nprocs),
            sys.executable,
            str(runner),
            str(data_file.resolve()),
            str(model_file.resolve()),
            str(output_path),
        ]
        if processors is not None:
            argv.extend(["--processors", processors])
        elif nprocs == 1:
            argv.extend(["--processors", "1 1 1"])
        if extra_args:
            argv.extend(extra_args)
        if runner_args:
            argv.extend(runner_args)
        # The launcher and the ranks of a bounded run share a process group of
        # their own, so that a timeout ends the ranks with it rather than
        # leaving them holding their devices.
        with sp.Popen(
            argv,
            stdout=sp.PIPE if capture else None,
            stderr=sp.PIPE if capture else None,
            text=True,
            start_new_session=timeout is not None,
        ) as process:
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except sp.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
                raise
        if capture:
            return {
                "returncode": process.returncode,
                "stdout": stdout,
                "stderr": stderr,
            }
        if process.returncode != 0:
            raise sp.CalledProcessError(process.returncode, argv)
        lines = output_path.read_text().strip().splitlines()
        rows = np.array(
            [list(map(float, line.split())) for line in lines[1:]],
            dtype=np.float64,
        )
        result: dict[str, Any] = {"pe": float(lines[0])}
        start = 0
        for name, width in output_columns:
            result[name] = rows[:, start : start + width]
            start += width
        if rows.shape[1] != start:
            raise ValueError(
                f"MPI runner produced {rows.shape[1]} columns; expected {start}"
            )
        return result
    finally:
        output_path.unlink(missing_ok=True)


def run_mpi_model_deviation(
    runner: Path,
    data_file: Path,
    model_file: Path,
    second_model_file: Path,
    deviation_file: Path,
    *,
    extra_args: list[str] | None = None,
) -> float:
    """Run the two-rank model-deviation driver and return rank-zero energy."""
    with tempfile.NamedTemporaryFile() as output:
        argv = [
            "mpirun",
            "-n",
            "2",
            sys.executable,
            str(runner),
            str(data_file),
            str(model_file),
            str(second_model_file),
            str(deviation_file),
            output.name,
        ]
        if extra_args:
            argv.extend(extra_args)
        sp.check_call(argv)
        return float(np.loadtxt(output.name, ndmin=1)[0])


requires_mpi = pytest.mark.skipif(
    shutil.which("mpirun") is None or importlib.util.find_spec("mpi4py") is None,
    reason="requires mpirun and mpi4py",
)


def check_graph_mpi(
    data_file: Path,
    model: Path,
    *,
    virial_rtol: float = 1e-8,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Compare two domains with the same archive and trajectory on one rank."""
    runner = Path(__file__).with_name("run_mpi_pair_deepmd_dpa3_pt2.py")
    single, multi = [
        run_mpi_pair_runner(
            runner, data_file, model, nprocs=ranks, extra_args=extra_args, timeout=600
        )
        for ranks in (1, 2)
    ]
    assert multi["pe"] == pytest.approx(single["pe"], rel=1e-8, abs=1e-10)
    np.testing.assert_allclose(multi["forces"], single["forces"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        multi["virials"], single["virials"], atol=1e-8, rtol=virial_rtol
    )
    return multi


def check_empty_graph_rank(data_file: Path, model: Path) -> None:
    """Require collective rejection when the middle slab has no owned or ghost atoms."""
    out = run_mpi_pair_runner(
        Path(__file__).with_name("run_mpi_pair_deepmd_dpa3_pt2.py"),
        data_file,
        model,
        nprocs=3,
        processors="3 1 1",
        capture=True,
        timeout=120,
    )
    combined = out["stdout"] + out["stderr"]
    assert out["returncode"] != 0, combined[-2000:]
    assert "zero owned+ghost atoms" in combined, combined[-2000:]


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
    lmp: Any,
    reference: dict[str, np.ndarray],
    units: str,
    *,
    centroid: bool,
    atol: float = 1e-12,
    virial_atol: float = 1e-12,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compare energy and ID-ordered atomic outputs on the current frame."""
    energy_scale, force_scale, pressure_scale = WATER_UNITS[units]
    energy = lmp.get_thermo("pe")
    ids = np.array(lmp.numpy.extract_atom("id")[: lmp.get_natoms()])
    forces = np.array(lmp.gather_atoms("f", 1, 3))
    # Keep the absolute tolerance in metal units for SI quantities.
    assert energy == pytest.approx(
        reference["expected_e"].sum() * energy_scale,
        rel=1e-6,
        abs=atol * min(1.0, energy_scale),
    )
    assert forces == pytest.approx(
        reference["expected_f"].reshape(-1) * force_scale,
        rel=1e-6,
        abs=atol * min(1.0, force_scale),
    )
    if centroid:
        # LAMMPS centroid stress has the opposite sign to the DeepPot virial.
        stress = np.array(lmp.gather("c_v", 1, 9)).reshape(-1, 9)
        virial = reference["expected_v"].reshape(-1, 9)[:, CENTROID_ORDER]
        assert -stress / pressure_scale == pytest.approx(
            virial * energy_scale, rel=1e-6, abs=virial_atol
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
    centroid: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Check initial water outputs and advance one step with the same model."""
    from lammps import lammps as Lammps

    centroid = centroid and WATER_UNITS[units][2] is not None and coeff == "* *"
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(
            atomic_lammps_commands(
                data_file, units, boundary=boundary, atom_map=atom_map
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
