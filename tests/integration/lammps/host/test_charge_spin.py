# SPDX-License-Identifier: LGPL-3.0-or-later
"""Default and explicit charge and spin states in ordinary and magnetic systems."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from tests.cases.data import (
    nio,
    water,
)
from tests.integration.lammps.fixtures.constants import (
    HBAR_METAL,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)
from tests.integration.lammps.fixtures.pair import (
    Lammps,
    atomic_lammps_commands,
)
from tests.integration.lammps.fixtures.spin import (
    spin_commands,
)
from tests.integration.lammps.fixtures.systems import (
    write_lmp_data,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)

pt2_file = MODEL_DIR / "chg_spin.pt2"
ref_file = MODEL_DIR / "chg_spin.expected"


@pytest.mark.parametrize("section", ["default", "explicit"])
def test_pair_deepmd_charge_spin(water_data: dict[str, Path], section: str) -> None:
    reference = read_expected_ref(ref_file)
    data = water_data["metal"]
    options = " charge_spin 1.0 2.0" if section == "explicit" else ""
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(data, atom_map="yes"))
        lmp.command(f"pair_style deepmd {pt2_file.resolve()}{options}")
        lmp.command("pair_coeff * *")
        lmp.command("run 0")
        energy = lmp.get_thermo("pe")
        assert energy == pytest.approx(reference[section]["expected_e"].sum())
        if section == "explicit":
            assert energy != pytest.approx(reference["default"]["expected_e"].sum())
        force = np.array(lmp.gather_atoms("f", 1, 3))
        assert force == pytest.approx(reference[section]["expected_f"])
        lmp.command("run 1")


spin_model = MODEL_DIR / "deeppot_dpa4_spin_chgspin.pt2"


@pytest.mark.parametrize("explicit", [False, True])
def test_pair_dpa4spin_charge_spin(tmp_path: Path, explicit: bool) -> None:
    refs = read_expected_ref(spin_model.with_suffix(".expected"))
    default = refs["lammps_default"]["expected_e"].sum()
    target = refs["lammps_explicit"]["expected_e"].sum()
    assert abs(target - default) > 1e-6
    reference = refs["lammps_explicit" if explicit else "lammps_default"]
    data_file = tmp_path / "spin.lmp"
    spin = nio.SPINS[0]
    write_lmp_data(water.BOX, nio.COORDS[0], nio.ATYPES + 1, data_file, spin=spin)
    options = "charge_spin 1.0 2.0" if explicit else ""
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(spin_commands(data_file, spin_model, "dpa4spin", options))
        lmp.command("run 0")
        energy = lmp.get_thermo("pe")
        assert energy == pytest.approx(reference["expected_e"].sum(), rel=1e-10)
        if explicit:
            assert energy != pytest.approx(default)
        np.testing.assert_allclose(
            lmp.gather_atoms("f", 1, 3), reference["expected_f"], atol=1e-8, rtol=0
        )
        magnetic = np.array(lmp.gather("c_fmprop", 1, 3)).reshape(-1, 3)
        scale = (np.linalg.norm(spin, axis=1) / HBAR_METAL)[:, None]
        expected = reference["expected_fm"].reshape(-1, 3) * scale
        assert np.max(np.abs(expected[:3])) > 1e-6
        np.testing.assert_allclose(magnetic, expected, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(magnetic[3:], 0)
        lmp.command("run 1")
