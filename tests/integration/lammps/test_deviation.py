# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model deviation units, parameter sources and atom membership."""

import re
from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases.data import (
    water,
)
from . import (
    constants,
)
from .launch import (
    run_lmp,
)
from .models import (
    MODEL_DIR,
    read_expected_ref,
)
from .pair import (
    CENTROID_COMMANDS,
    CENTROID_ORDER,
    WATER_UNITS,
    Lammps,
    atomic_lammps_commands,
    deviation_row,
)
from .systems import (
    write_lmp_data,
)

models = [MODEL_DIR / f"model_devi_md{i}.pt2" for i in range(2)]
# The parameterized oxygen model maps every site to LAMMPS type 1.
type_all = np.array([1, 1, 1, 1, 1, 1])

# fparam/aparam for the model_devi models (numb_fparam=1, numb_aparam=1)
fparam_val = 0.25852028
aparam_val = 0.25852028


@pytest.fixture(scope="module")
def reference() -> dict[str, np.ndarray]:
    return read_expected_ref(MODEL_DIR / "model_devi.expected")["lammps"]


@pytest.mark.parametrize(
    ("units", "mode"),
    [
        ("metal", "default"),
        ("metal", "absolute"),
        ("real", "absolute"),
        ("si", "relative"),
        ("si", "relative_v"),
    ],
)
def test_pair_deepmd_model_devi(
    tmp_path: Path, reference: dict[str, np.ndarray], units: str, mode: str
) -> None:
    """Compare the driving model and deviation statistics on one frame."""
    data = tmp_path / "water.lmp"
    output = tmp_path / "deviation.out"
    distance_scale = constants.dist_metal2si if units == "si" else 1.0
    energy_scale, force_scale, pressure_scale = WATER_UNITS[units]
    write_lmp_data(
        water.BOX * distance_scale, water.COORD * distance_scale, type_all, data
    )

    forces = np.stack((reference["f"], reference["f2"])).reshape(2, -1, 3)
    atomic = np.stack((reference["av"], reference["av2"])).reshape(2, -1, 9)
    options = ""
    if mode == "relative":
        options = f"relative {force_scale}"
    elif mode == "relative_v":
        options = f"relative_v {energy_scale}"
    if mode != "default":
        options += f" fparam {fparam_val}"

    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(data, units, masses=(16,)))
        lmp.command(
            f"pair_style deepmd {models[0]} {models[1]} "
            f"out_file {output} out_freq 1 atomic {options} aparam {aparam_val}"
        )
        lmp.command("pair_coeff * *")
        if mode == "absolute":
            lmp.commands_list(CENTROID_COMMANDS)
        lmp.command("run 0")
        energy = lmp.get_thermo("pe") / energy_scale
        assert energy == pytest.approx(reference["e"].item())
        force = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
        assert force / force_scale == pytest.approx(forces[0])
        if mode == "absolute":
            stress = np.array(lmp.gather("c_v", 1, 9)).reshape(-1, 9)
            assert stress / (pressure_scale * energy_scale) == pytest.approx(
                -atomic[0][:, CENTROID_ORDER]
            )

    # LAMMPS scales the deviation columns even for relative output. Compare
    # in model units so the absolute tolerance also resolves SI energies.
    md = np.loadtxt(output)
    md[1:4] /= energy_scale
    md[4:] /= force_scale
    expected = deviation_row(forces, atomic.sum(axis=1), mode=mode)
    assert md[1:] == pytest.approx(expected)


@pytest.mark.parametrize("ranks", [1, pytest.param(2, marks=pytest.mark.mpi)])
@pytest.mark.parametrize("pair_style", ["deepmd", "deepspin", "dpa4spin"])
def test_membership_between_deviation_samples(
    pair_style: str, tmp_path: Path, ranks: int
) -> None:
    """A membership swap on an unsampled step invalidates every cached list."""
    spin = pair_style != "deepmd"
    model = MODEL_DIR / ("deeppot_dpa4c_spin_lmp.pt2" if spin else "deeppot_sea.pt2")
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
    output = run_lmp(tmp_path, commands, ranks=ranks)
    energies = re.findall(r"^\s*2\s+([-+0-9.eE]+)\s+0\s*$", output, re.MULTILINE)
    assert len(energies) == 2, output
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
