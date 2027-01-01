# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model deviation units, parameter sources and atom membership."""

import re
from pathlib import (
    Path,
)

import numpy as np
import pytest

from tests.cases.data import (
    water,
)
from tests.integration.lammps.fixtures import (
    constants,
)
from tests.integration.lammps.fixtures.launch import (
    read_force_dump,
    run_lmp,
    run_mpi,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)
from tests.integration.lammps.fixtures.pair import (
    CENTROID_COMMANDS,
    CENTROID_ORDER,
    WATER_UNITS,
    Lammps,
    atomic_lammps_commands,
    centroid_virials,
    deviation_option,
    deviation_row,
    read_deviation,
)
from tests.integration.lammps.fixtures.systems import (
    write_lmp_data,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)

NONFINITE_FORCE = "DeePMD model 2 at step 0 on rank 0: Nonfinite DeePMD output force"
models = [MODEL_DIR / f"model_devi_md{i}.pt2" for i in range(2)]
# The parameterized oxygen model maps every site to LAMMPS type 1.
type_all = np.ones(len(water.COORD), dtype=int)


@pytest.fixture(scope="module")
def references() -> dict[str, dict[str, np.ndarray]]:
    return read_expected_ref(MODEL_DIR / "model_devi.expected")


@pytest.mark.parametrize(
    ("units", "mode", "explicit_frame", "centroid"),
    [
        ("metal", "absolute", False, False),
        ("metal", "absolute", True, True),
        ("real", "absolute", True, True),
        ("si", "relative", True, False),
        ("si", "relative_v", True, False),
    ],
)
def test_pair_deepmd_model_devi(
    tmp_path: Path,
    references: dict[str, dict[str, np.ndarray]],
    units: str,
    mode: str,
    explicit_frame: bool,
    centroid: bool,
) -> None:
    """Compare the driving model and deviation statistics on one frame."""
    data = tmp_path / "water.lmp"
    output = tmp_path / "deviation.out"
    distance_scale = constants.dist_metal2si if units == "si" else 1.0
    energy_scale, force_scale = WATER_UNITS[units]
    write_lmp_data(
        water.BOX * distance_scale, water.COORD * distance_scale, type_all, data
    )

    reference = references["override" if explicit_frame else "lammps"]
    forces = np.stack((reference["f"], reference["f2"])).reshape(2, -1, 3)
    atomic = np.stack((reference["av"], reference["av2"])).reshape(2, -1, 9)
    options = deviation_option(units, mode)
    if explicit_frame:
        options += " fparam 0.5"

    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(data, units, masses=(16,)))
        lmp.command(
            f"pair_style deepmd {models[0]} {models[1]} "
            f"out_file {output} out_freq 1 atomic {options} aparam {water.DEFAULT_FPARAM}"
        )
        lmp.command("pair_coeff * *")
        if centroid:
            lmp.commands_list(CENTROID_COMMANDS)
        lmp.command("run 0")
        energy = lmp.get_thermo("pe") / energy_scale
        assert energy == pytest.approx(reference["e"].item())
        force = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
        assert force / force_scale == pytest.approx(forces[0])
        if centroid:
            assert centroid_virials(lmp) / energy_scale == pytest.approx(
                atomic[0][:, CENTROID_ORDER]
            )

    expected = deviation_row(forces, atomic.sum(axis=1), mode=mode)
    assert read_deviation(output, units, mode) == pytest.approx(expected)


@pytest.mark.mpi
def test_nonfinite_secondary_model(tmp_path: Path) -> None:
    """A coincident pair reaches only the second model. The other rank is empty."""
    model = MODEL_DIR / "deeppot_sea.pt2"
    driver = MODEL_DIR / "deeppot_sea_pairexcl.pt2"
    run_lmp(
        tmp_path,
        [
            "units metal",
            "atom_style atomic",
            "boundary f f f",
            "processors * 1 1",
            "region box block 0 50 0 50 0 50",
            "create_box 1 box",
            "create_atoms 1 single 5 5 5",
            "create_atoms 1 single 5 5 5",
            "mass * 16",
            f"pair_style deepmd {driver} {model} out_freq 1 atomic",
            "pair_coeff * * O",
            "run 0",
        ],
        ranks=2,
        diagnostic=NONFINITE_FORCE,
    )
    report = (tmp_path / "model_devi.out").read_text().splitlines()
    assert len(report) == 1 and report[0].startswith("#")


@pytest.mark.mpi
def test_rejected_member_preserves_forces(tmp_path: Path) -> None:
    """Rejection leaves the preceding pair style's force on each atom intact."""
    output = tmp_path / "model_devi.out"
    run_mpi(
        "rejected_member",
        2,
        MODEL_DIR / "deeppot_sea_pairexcl.pt2",
        MODEL_DIR / "deeppot_sea.pt2",
        output,
        NONFINITE_FORCE,
        timeout=120,
    )
    report = output.read_text().splitlines()
    assert len(report) == 1 and report[0].startswith("#")


@pytest.mark.parametrize("ranks", [1, pytest.param(2, marks=pytest.mark.mpi)])
@pytest.mark.parametrize("pair_style", ["deepmd", "deepspin", "dpa4spin"])
def test_membership_between_deviation_samples(
    pair_style: str, tmp_path: Path, ranks: int
) -> None:
    """A membership swap on an unsampled step invalidates every cached list."""
    spin = pair_style != "deepmd"
    model = (
        MODEL_DIR
        / {
            "deepmd": "deeppot_sea.pt2",
            "deepspin": "deeppot_dpa_spin.pt2",
            "dpa4spin": "deeppot_dpa4c_spin_lmp.pt2",
        }[pair_style]
    )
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
    assert np.isfinite(np.asarray(energies, dtype=float)).all(), energies
    assert float(energies[0]) == pytest.approx(float(energies[1]), abs=1e-10, rel=0)
    forces = read_force_dump(tmp_path / "cached", 4)
    rebuilt = read_force_dump(tmp_path / "rebuilt", 4)
    assert np.linalg.norm(forces[2]) > 0
    np.testing.assert_array_equal(forces[3], 0)
    np.testing.assert_allclose(forces, rebuilt, atol=1e-10, rtol=0)
    deviation = np.loadtxt(tmp_path / "deviation")
    np.testing.assert_array_equal(deviation[:, 0], [0, 2, 2])
    np.testing.assert_allclose(deviation[:, 1:], 0.0, atol=1e-12)
