# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native-spin frame and atomic parameters across runs and MPI domains."""

import re
from collections.abc import (
    Callable,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from tests.integration.lammps.fixtures.launch import (
    read_force_dump,
    run_lmp,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)
from tests.integration.lammps.fixtures.reference import reference_eval as reference_eval

_MODEL = MODEL_DIR / "deeppot_dpa4c_spin_lmp_params.pt2"


@pytest.mark.parametrize(
    ("options", "setup", "frame", "atomic", "steps", "empty_rank", "minimize"),
    [
        pytest.param(
            "fparam 0.3 -0.2 aparam 0.1",
            [],
            [0.3, -0.2],
            [0.1, 0.1],
            0,
            False,
            False,
            id="constants",
        ),
        pytest.param(
            "fparam_from_compute cm aparam_from_compute ids",
            ["compute cm all com", "compute ids all property/atom id"],
            [16.5, 6.0],
            [1.0, 2.0],
            0,
            True,
            False,
            id="empty-rank",
            marks=pytest.mark.mpi,
        ),
        pytest.param(
            "fparam_from_fix sample aparam_from_fix ids",
            [
                "variable param equal 0.5",
                "fix sample all ave/time 1 1 1 v_param",
                "fix ids all store/state 0 id",
            ],
            [0.5, 0.5],
            [1.0, 2.0],
            1,
            False,
            False,
            id="fixes",
        ),
        pytest.param(
            "fparam_from_compute cm aparam_from_compute xpos",
            ["compute cm all com", "compute xpos all property/atom x"],
            [16.7, 6.0],
            [16.2, 17.2],
            2,
            False,
            False,
            id="positions",
        ),
        pytest.param(
            "fparam_from_compute sums aparam 0.1",
            [
                "compute xy all property/atom x y",
                "compute sums all reduce sum c_xy[1] c_xy[2]",
            ],
            [33.4, 12.0],
            [0.1, 0.1],
            2,
            False,
            True,
            id="frame-vector",
        ),
        pytest.param(
            "fparam 0.3 -0.2 aparam_from_compute mapped",
            [
                "compute ids all property/atom id",
                "compute cm all com",
                "compute mapped all global/atom c_ids c_cm",
            ],
            [0.3, -0.2],
            [16.7, 6.0],
            2,
            False,
            True,
            id="mapped-atoms",
        ),
        pytest.param(
            "fparam_from_compute cm aparam_from_fix xpos",
            ["compute cm all com", "fix xpos all store/state 1 x"],
            [16.7, 6.0],
            [16.1, 17.1],
            2,
            False,
            False,
            id="stored-position",
        ),
    ],
)
def test_host_parameter_sources(
    tmp_path: Path,
    reference_eval: Callable[..., dict[str, np.ndarray]],
    options: str,
    setup: list[str],
    frame: list[float],
    atomic: list[float],
    steps: int,
    empty_rank: bool,
    minimize: bool,
) -> None:
    assert _MODEL.is_file(), _MODEL
    commands = [
        "units metal",
        *(["boundary f f f"] if empty_rank else []),
        "atom_style spin",
        "atom_modify map yes",
        "region cell block 0 64 0 13 0 13 units box",
        "create_box 2 cell",
        "create_atoms 1 single 16 6 6 units box",
        "create_atoms 2 single 17 6 6 units box",
        "mass * 12",
        "set atom * spin/atom 1.2 0 0 1",
        *setup,
        f'pair_style dpa4spin "{_MODEL}" {options}',
        "pair_coeff * * Ni O",
        "compute monitor all com",
        "thermo_style custom step c_monitor[1] pe",
        "thermo_modify format float %.16g",
        "timestep 0.001",
        "fix shift all move linear 100 0 0 units box",
    ]

    def run(ranks: int, output_file: str) -> str:
        return run_lmp(
            tmp_path,
            [
                *([f"processors {ranks} 1 1"] if ranks > 1 else []),
                *commands,
                f"run {steps}",
                f"write_dump all custom {output_file} id fx fy fz modify sort id format float %.16g",
            ],
            ranks=ranks,
        )

    output = run(1, "forces")
    thermo = output.split("PotEng", 1)[1].split("Loop time", 1)[0]
    center_x, energy = map(float, thermo.splitlines()[-1].split()[-2:])
    assert center_x == pytest.approx(16.5 + 0.1 * steps)
    forces = read_force_dump(tmp_path / "forces", 2)
    ref = reference_eval(
        _MODEL,
        np.array([[16.0 + 0.1 * steps, 6.0, 6.0, 17.0 + 0.1 * steps, 6.0, 6.0]]),
        None if empty_rank else np.diag([64.0, 13.0, 13.0]),
        [0, 1],
        spin=np.array([[[0.0, 0.0, 1.2], [0.0, 0.0, 1.2]]]),
        fparam=np.array([frame]),
        aparam=np.array(atomic).reshape(1, 2, 1),
    )
    np.testing.assert_allclose(energy, ref["energy"].item(), atol=1e-9)
    np.testing.assert_allclose(forces, ref["force"][0], atol=1e-9)
    if empty_rank:
        # Fixed boundaries leave no periodic ghost images on either rank.
        output = run(2, "forces_mpi")
        assert re.search(r"^Nlocal:.*\s0 min$", output, re.MULTILINE)
        assert re.search(r"^Nghost:.*\s0 max", output, re.MULTILINE)
        thermo = output.split("PotEng", 1)[1].split("Loop time", 1)[0]
        assert float(thermo.splitlines()[-1].split()[-1]) == pytest.approx(
            energy, abs=1e-9, rel=0
        )
        np.testing.assert_allclose(
            read_force_dump(tmp_path / "forces_mpi", 2),
            forces,
            atol=1e-9,
            rtol=0,
        )
    if minimize:
        run_lmp(
            tmp_path,
            [*commands, "min_style cg", "minimize 0.0 1e-8 10 100"],
            diagnostic="Compute-derived model parameters are unsupported during minimization",
        )


def test_respa_refreshes_frame_compute(tmp_path: Path) -> None:
    assert _MODEL.is_file(), _MODEL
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
pair_style hybrid/overlay dpa4spin "{_MODEL}" fparam_from_compute cm aparam 0.1 zero 4.0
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
    output = run_lmp(tmp_path, script)
    energies = [
        float(line.split()[1])
        for line in output.splitlines()
        if len(line.split()) == 2 and line.split()[0] == "1"
    ]
    assert len(energies) == 2 and np.isfinite(energies).all(), energies
    np.testing.assert_allclose(energies[0], energies[1], atol=1e-9, rtol=0)
    forces = [read_force_dump(tmp_path / name, 2) for name in ("dynamic", "static")]
    np.testing.assert_allclose(*forces, atol=1e-9, rtol=0)
