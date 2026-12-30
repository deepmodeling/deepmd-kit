# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the stored magnetic force through the registered LAMMPS adapter.

The native-spin pair styles store the precession magnetic force of the
LAMMPS SPIN package, |m|/hbar times -dE/dS.
"""

from __future__ import (
    annotations,
)

import os
import re
import shutil
import subprocess
from contextlib import (
    contextmanager,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest

from .constants import (
    HBAR_METAL,
)
from .models import (
    MODEL_DIR,
)
from .pair import (
    Lammps,
    run_pressure,
)
from .spin import (
    set_pair_scale,
)
from .systems import (
    write_lmp_data,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from pathlib import (
        Path,
    )

_MODEL = MODEL_DIR / "deeppot_dpa4c_spin_lmp.pt2"
_BOX = np.array([0.0, 6.0, 0.0, 6.0, 0.0, 6.0, 0.0, 0.0, 0.0])
_COORD = np.array(
    [
        [1.0, 1.0, 1.0],
        [3.2, 1.4, 1.1],
        [1.3, 1.8, 1.0],
        [0.4, 1.2, 1.6],
        [3.6, 2.0, 1.3],
        [3.4, 0.7, 1.7],
    ]
)
_SPIN = np.array(
    [
        [0.0, 0.0, 0.0],
        [-0.07, 0.09, 0.03],
        [0.02, -0.06, 0.08],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
)
_TYPE = np.array([1, 1, 1, 2, 2, 2], dtype=np.int32)


@pytest.fixture
def data_file(tmp_path: Path) -> Path:
    path = tmp_path / "nio.lmp"
    write_lmp_data(_BOX, _COORD, _TYPE, path, spin=_SPIN)
    return path


@contextmanager
def _system(data_file: Path, style: str = "dpa4spin") -> Iterator[Lammps]:
    model = _MODEL
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        for command in (
            "units metal",
            "atom_style spin",
            "atom_modify map yes",
            f"read_data {data_file.resolve()}",
            "mass 1 58.6934",
            "mass 2 15.9994",
            f"pair_style {style} {model.resolve()}",
            "pair_coeff * * Ni O",
            "neighbor 2.0 bin",
            "compute fmprop all property/atom fmx fmy fmz",
            "compute spprop all property/atom spx spy spz sp",
            "run 0",
        ):
            lmp.command(command)
        yield lmp


def _gather(lmp: Lammps, name: str, columns: int) -> np.ndarray:
    return np.array(lmp.gather(name, 1, columns)).reshape(-1, columns)


@pytest.mark.parametrize("magnitude", [0.0, 1e-8, 0.2], ids=["zero", "tiny", "finite"])
def test_precession_matches_energy_gradient(data_file: Path, magnitude: float) -> None:
    """Check every component of |m|/hbar * (-dE/dS), including at S=0."""
    spin = _SPIN.copy()
    spin[0] = magnitude * np.array([2.0, -1.0, 2.0]) / 3.0
    write_lmp_data(_BOX, _COORD, _TYPE, data_file, spin=spin)
    with _system(data_file) as lmp:
        analytic = _gather(lmp, "c_fmprop", 3)[0]
        initial = _gather(lmp, "c_spprop", 4)[0]
        moment = initial[:3] * initial[3]
        eps = 1e-5
        gradient = np.empty(3)
        for component in range(3):
            energies = []
            for sign in (1, -1):
                displaced = moment.copy()
                displaced[component] += sign * eps
                norm = np.linalg.norm(displaced)
                direction = displaced / norm
                # Both displaced norms are positive even when the centre is S=0.
                # LAMMPS's set command rejects an exactly zero magnitude.
                lmp.command(
                    f"set atom 1 spin/atom {norm:.17g} "
                    + " ".join(f"{value:.17g}" for value in direction)
                )
                lmp.command("run 0")
                energies.append(lmp.get_thermo("pe"))
            gradient[component] = -(energies[0] - energies[1]) / (2 * eps)
    assert np.all(np.abs(gradient) > 1e-9), (
        "Every tested spin component must be live",
        gradient,
    )
    # Check components separately: a norm-only comparison could hide a sign
    # error in a small transverse component. A zero moment stores exactly zero.
    factor = initial[3] / HBAR_METAL
    np.testing.assert_allclose(
        analytic, factor * gradient, rtol=5e-3, atol=1e-11 * factor
    )


def test_deepspin_matches_dpa4spin(data_file: Path) -> None:
    """pair_style deepspin stores the outputs dpa4spin does."""
    with _system(data_file) as lmp:
        expected = {name: _gather(lmp, name, 3) for name in ("c_fmprop", "f")}
        energy = lmp.get_thermo("pe")
    assert np.linalg.norm(expected["c_fmprop"]) > 1e-8
    np.testing.assert_array_equal(expected["c_fmprop"][0], 0.0)
    with _system(data_file, style="deepspin") as lmp:
        for name, value in expected.items():
            np.testing.assert_allclose(
                _gather(lmp, name, 3), value, rtol=1e-10, atol=1e-14
            )
        assert lmp.get_thermo("pe") == pytest.approx(energy, rel=1e-12)


def test_pair_scale_and_repeated_compute(data_file: Path) -> None:
    """Exercise the actual extract/scale and force accumulation paths."""
    with _system(data_file) as lmp:
        magnetic_force = _gather(lmp, "c_fmprop", 3)
        force = _gather(lmp, "f", 3)
        energy = lmp.get_thermo("pe")
        set_pair_scale(lmp, 2.75)
        for _ in range(2):
            lmp.command("run 0")
            np.testing.assert_allclose(
                _gather(lmp, "c_fmprop", 3),
                2.75 * magnetic_force,
                rtol=1e-10,
                atol=1e-14,
            )
            np.testing.assert_allclose(
                _gather(lmp, "f", 3), 2.75 * force, rtol=1e-10, atol=1e-14
            )
            assert lmp.get_thermo("pe") == pytest.approx(2.75 * energy, rel=1e-12)


@pytest.mark.parametrize(
    "kokkos",
    [False, pytest.param(True, marks=pytest.mark.kokkos)],
    ids=["host", "kokkos"],
)
def test_change_units_after_pair_style(tmp_path: Path, kokkos: bool) -> None:
    model = _MODEL.with_name("deeppot_dpa4c_spin_lmp_kokkos.pt2") if kokkos else _MODEL
    lmp = os.environ["DEEPMD_KOKKOS_LMP"] if kokkos else shutil.which("lmp")
    assert lmp and model.is_file()
    args = [lmp]
    if kokkos:
        args.extend(
            [
                "-k",
                "on",
                "g",
                "1",
                "-sf",
                "kk",
                "-pk",
                "kokkos",
                "newton",
                "on",
                "neigh",
                "half",
                "gpu/aware",
                "off",
            ]
        )
    script = tmp_path / "units.in"
    style = "dpa4spin/kk" if kokkos else "dpa4spin"
    script.write_text(
        "units metal\natom_style spin\natom_modify map yes\n"
        f"pair_style {style} {model}\nunits real\n"
        "region box block 0 10 0 10 0 10\ncreate_box 2 box\n"
        "create_atoms 1 single 3 3 3\nmass * 12\npair_coeff * * Ni O\nrun 0\n"
    )
    run = subprocess.run(
        [*args, "-in", str(script), "-log", "none"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode != 0
    assert "requires units metal" in run.stdout + run.stderr


@pytest.mark.parametrize(
    ("options", "setup", "frame", "atomic", "steps"),
    [
        ("fparam 0.3 -0.2 aparam 0.1", [], [0.3, -0.2], [0.1, 0.1], 0),
        pytest.param(
            "fparam_from_compute cm aparam_from_compute ids",
            ["compute cm all com", "compute ids all property/atom id"],
            [16.5, 6.0],
            [1.0, 2.0],
            0,
            marks=pytest.mark.mpi,
        ),
        (
            "fparam_from_fix spring aparam_from_fix ids",
            ["fix spring all spring/self 1.0", "fix ids all store/state 0 id"],
            [0.0, 0.0],
            [1.0, 2.0],
            0,
        ),
        (
            "fparam_from_compute cm aparam_from_compute xpos",
            ["compute cm all com", "compute xpos all property/atom x"],
            [16.7, 6.0],
            [16.2, 17.2],
            2,
        ),
        (
            "fparam_from_compute sums aparam 0.1",
            [
                "compute xy all property/atom x y",
                "compute sums all reduce sum c_xy[1] c_xy[2]",
            ],
            [33.4, 12.0],
            [0.1, 0.1],
            2,
        ),
        (
            "fparam 0.3 -0.2 aparam_from_compute mapped",
            [
                "compute ids all property/atom id",
                "compute cm all com",
                "compute mapped all global/atom c_ids c_cm",
            ],
            [0.3, -0.2],
            [16.7, 6.0],
            2,
        ),
        (
            "fparam_from_compute cm aparam_from_fix xpos",
            ["compute cm all com", "fix xpos all store/state 1 x"],
            [16.7, 6.0],
            [16.1, 17.1],
            2,
        ),
    ],
)
def test_host_parameter_sources(
    tmp_path: Path,
    reference_eval: Callable[..., tuple[np.ndarray, ...]],
    options: str,
    setup: list[str],
    frame: list[float],
    atomic: list[float],
    steps: int,
) -> None:
    model = _MODEL.with_name("deeppot_dpa4c_spin_lmp_params.pt2")
    lmp = shutil.which("lmp")
    assert lmp and model.is_file(), model
    commands = [
        "units metal",
        "atom_style spin",
        "atom_modify map yes",
        "region cell block 0 64 0 13 0 13 units box",
        "create_box 2 cell",
        "create_atoms 1 single 16 6 6 units box",
        "create_atoms 2 single 17 6 6 units box",
        "mass * 12",
        "set atom * spin/atom 1.2 0 0 1",
        *setup,
        f'pair_style dpa4spin "{model}" {options}',
        "pair_coeff * * Ni O",
        "compute monitor all com",
        "thermo_style custom step c_monitor[1] pe",
        "thermo_modify format float %.16g",
        "timestep 0.001",
        "fix shift all move linear 100 0 0 units box",
        f"run {steps}",
        "write_dump all custom forces id fx fy fz modify sort id format float %.16g",
    ]
    if options == "fparam_from_compute cm aparam_from_compute ids":
        commands.insert(1, "boundary f f f")
    result = subprocess.run(
        [lmp, "-log", "none"],
        input="\n".join(commands) + "\n",
        cwd=tmp_path,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert result.returncode == 0, result.stdout
    thermo = result.stdout.split("PotEng", 1)[1].split("Loop time", 1)[0]
    center_x, energy = map(float, thermo.splitlines()[-1].split()[-2:])
    assert center_x == pytest.approx(16.5 + 0.1 * steps)
    forces = np.loadtxt(tmp_path / "forces", skiprows=9)[:, 1:]
    ref = reference_eval(
        model,
        np.array([[16.0 + 0.1 * steps, 6.0, 6.0, 17.0 + 0.1 * steps, 6.0, 6.0]]),
        np.diag([64.0, 13.0, 13.0]).reshape(1, 9),
        [0, 1],
        spin=np.array([[[0.0, 0.0, 1.2], [0.0, 0.0, 1.2]]]),
        fparam=np.array([frame]),
        aparam=np.array(atomic).reshape(1, 2, 1),
    )
    np.testing.assert_allclose(energy, ref[0].item(), atol=1e-9)
    np.testing.assert_allclose(forces, ref[1][0], atol=1e-9)
    if options == "fparam_from_compute cm aparam_from_compute ids":
        mpi = shutil.which("mpirun")
        assert mpi, "mpirun required for the empty-rank collective"
        # Fixed boundaries leave no periodic ghost images on either rank.
        parallel = commands.copy()
        parallel.insert(1, "processors 2 1 1")
        parallel[-1] = parallel[-1].replace("custom forces", "custom forces_mpi")
        run = subprocess.run(
            [mpi, "-np", "2", lmp, "-log", "none"],
            input="\n".join(parallel) + "\n",
            cwd=tmp_path,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
            env={
                **os.environ,
                "OMPI_ALLOW_RUN_AS_ROOT": "1",
                "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
            },
        )
        assert run.returncode == 0, run.stdout
        assert re.search(r"^Nlocal:.*\s0 min$", run.stdout, re.MULTILINE)
        assert re.search(r"^Nghost:.*\s0 max", run.stdout, re.MULTILINE)
        thermo = run.stdout.split("PotEng", 1)[1].split("Loop time", 1)[0]
        assert float(thermo.splitlines()[-1].split()[-1]) == pytest.approx(
            energy, abs=1e-9, rel=0
        )
        np.testing.assert_allclose(
            np.loadtxt(tmp_path / "forces_mpi", skiprows=9)[:, 1:],
            forces,
            atol=1e-9,
            rtol=0,
        )
    if (
        options.startswith("fparam_from_compute sums")
        or "aparam_from_compute mapped" in options
    ):
        commands[-2:] = ["min_style cg", "minimize 0.0 1e-8 10 100"]
        trial = subprocess.run(
            [lmp, "-log", "none"],
            input="\n".join(commands) + "\n",
            cwd=tmp_path,
            text=True,
            capture_output=True,
        )
        assert trial.returncode != 0
        assert (
            "Compute-derived model parameters are unsupported during minimization"
            in trial.stdout + trial.stderr
        )


@pytest.mark.parametrize("ranks", [1, pytest.param(2, marks=pytest.mark.mpi)])
@pytest.mark.parametrize("pair_style", ["deepmd", "deepspin", "dpa4spin"])
def test_membership_between_deviation_samples(
    pair_style: str, tmp_path: Path, ranks: int
) -> None:
    """A membership swap on an unsampled step invalidates every cached list."""
    exe = shutil.which("lmp")
    mpi = shutil.which("mpirun")
    assert exe and (ranks == 1 or mpi), "LAMMPS and an MPI launcher are required"
    spin = pair_style != "deepmd"
    model = _MODEL if spin else _MODEL.with_name("deeppot_sea.pt2")
    assert model.is_file(), model
    # The second rank owns neither an atom nor a ghost. Swapping equally
    # many members keeps the model extent fixed but changes its edges.
    commands = f"""units metal
boundary f f f
processors * 1 1
atom_style {"spin" if spin else "atomic"}
atom_modify map yes
region cell block 0 64 0 16 0 16 units box
create_box 2 cell
create_atoms 1 single 8 8 8 units box
create_atoms 1 single 9 8 8 units box
create_atoms 2 single 10 8 8 units box
create_atoms 1 single 17 8 8 units box
mass * 55
{"set atom * spin/atom 1.2 0 0 1" if spin else ""}
pair_style {pair_style} "{model}" "{model}" out_freq 2 out_file deviation
pair_coeff * * {"Ni" if spin else "O"} NULL
neigh_modify every 10 delay 0 check no
thermo_style custom step pe nbuild
thermo_modify norm no format float %.17g
thermo 1
run 0
set atom 3 type 1
set atom 4 type 2
run 2 pre no post no
write_dump all custom cached id fx fy fz modify sort id format float %.17g
run 0
write_dump all custom rebuilt id fx fy fz modify sort id format float %.17g
"""
    launch = [mpi, "-n", str(ranks)] if ranks > 1 else []
    run = subprocess.run(
        [*launch, exe, "-log", "none"],
        input=commands,
        cwd=tmp_path,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
        env={
            **os.environ,
            "OMPI_ALLOW_RUN_AS_ROOT": "1",
            "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
        },
    )
    assert run.returncode == 0, run.stdout
    energies = re.findall(r"^\s*2\s+([-+0-9.eE]+)\s+0\s*$", run.stdout, re.MULTILINE)
    assert len(energies) == 2, run.stdout
    assert float(energies[0]) == pytest.approx(float(energies[1]), abs=1e-10, rel=0)
    forces = np.loadtxt(tmp_path / "cached", skiprows=9)[:, 1:]
    assert np.linalg.norm(forces[2]) > 0
    np.testing.assert_array_equal(forces[3], 0)
    np.testing.assert_allclose(
        forces, np.loadtxt(tmp_path / "rebuilt", skiprows=9)[:, 1:], atol=1e-10, rtol=0
    )
    deviation = np.loadtxt(tmp_path / "deviation")
    np.testing.assert_array_equal(deviation[:, 0], [0, 2, 2])
    np.testing.assert_allclose(deviation[:, 1:], 0.0, atol=1e-12)


def test_respa_refreshes_frame_compute(tmp_path: Path) -> None:
    model = _MODEL.with_name("deeppot_dpa4c_spin_lmp_params.pt2")
    lmp = shutil.which("lmp")
    assert lmp and model.is_file(), model
    script = f"""units metal
atom_style spin
atom_modify map yes
region cell block 0 64 0 13 0 13 units box
create_box 2 cell
create_atoms 1 single 16 6 6 units box
create_atoms 2 single 17 6 6 units box
mass * 12
set atom * spin/atom 1.2 0 0 1
compute cm all com
pair_style hybrid/overlay dpa4spin "{model}" fparam_from_compute cm aparam 0.1 zero 4.0
pair_coeff * * dpa4spin Ni O
pair_coeff * * zero
velocity all set 100 0 0 units box
fix integrate all nve
timestep 0.001
run_style respa 2 2 hybrid 1 2
thermo_style custom step pe
thermo_modify format float %.17g
run 1
write_dump all custom dynamic id fx fy fz modify sort id format float %.17g
run_style verlet
run 0
write_dump all custom static id fx fy fz modify sort id format float %.17g
"""
    run = subprocess.run(
        [lmp, "-log", "none"],
        input=script,
        text=True,
        capture_output=True,
        cwd=tmp_path,
        timeout=120,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    energies = [
        float(line.split()[1])
        for line in run.stdout.splitlines()
        if len(line.split()) == 2 and line.split()[0] == "1"
    ]
    assert len(energies) == 2
    np.testing.assert_allclose(energies[0], energies[1], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        np.loadtxt(tmp_path / "dynamic", skiprows=9),
        np.loadtxt(tmp_path / "static", skiprows=9),
        atol=1e-9,
        rtol=0,
    )


@pytest.mark.parametrize("style", ["dpa4spin", "deepspin"])
def test_host_spin_overlay_pressure(style: str) -> None:
    model = _MODEL
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        assert lmp.has_style("pair", style)
        for command in (
            "units metal",
            "atom_style spin",
            "atom_modify map yes",
            "region box block 0 13 0 13 0 13",
            "create_box 2 box",
            "create_atoms 1 single 12.4 6 6",
            "create_atoms 2 single 0.7 6.3 6.1",
            "mass * 12",
            "set atom * spin/atom 1.2 0 0 1",
            f'pair_style {style} "{model}"',
            "pair_coeff * * Ni O",
        ):
            lmp.command(command)
        reference = run_pressure(lmp)
        lmp.command(f'pair_style hybrid/overlay {style} "{model}" zero 4.0')
        lmp.command(f"pair_coeff * * {style} Ni O")
        lmp.command("pair_coeff * * zero")
        overlay = run_pressure(lmp)

    assert np.linalg.norm(reference) > 0
    np.testing.assert_allclose(overlay, reference, rtol=1e-5, atol=1e-5)
