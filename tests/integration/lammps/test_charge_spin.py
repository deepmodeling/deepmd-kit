# SPDX-License-Identifier: LGPL-3.0-or-later
"""Default and explicit charge and spin states in ordinary and magnetic systems."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases.data import (
    water,
)
from .constants import (
    HBAR_METAL,
)
from .models import (
    MODEL_DIR,
    read_expected_ref,
)
from .pair import (
    Lammps,
    atomic_lammps_commands,
)
from .spin import (
    spin_commands,
)
from .systems import (
    write_lmp_data,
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
coord = np.array(
    [
        [1.0, 1.0, 1.0],
        [3.2, 1.4, 1.1],
        [1.3, 1.8, 1.0],
        [0.4, 1.2, 1.6],
        [3.6, 2.0, 1.3],
        [3.4, 0.7, 1.7],
    ]
)
spin = np.array(
    [
        [0.11, 0.05, -0.02],
        [-0.07, 0.09, 0.03],
        [0.02, -0.06, 0.08],
        [0.01, -0.01, 0.02],
        [-0.02, 0.03, -0.01],
        [0.015, 0.02, -0.03],
    ]
)
# Model ``type_map`` is ["Ni", "O"]; the generator's atype [0,0,0,1,1,1]
# -> LAMMPS types [1,1,1,2,2,2] under identity ``pair_coeff * *``.
type_NiO = np.array([1, 1, 1, 2, 2, 2])


@pytest.mark.parametrize("explicit", [False, True])
def test_pair_deepspin_charge_spin(tmp_path: Path, explicit: bool) -> None:
    refs = read_expected_ref(spin_model.with_suffix(".expected"))
    default = refs["lammps_default"]["expected_e"].sum()
    target = refs["lammps_explicit"]["expected_e"].sum()
    assert abs(target - default) > 1e-6
    reference = refs["lammps_explicit" if explicit else "lammps_default"]
    data_file = tmp_path / "spin.lmp"
    write_lmp_data(water.BOX, coord, type_NiO, data_file, spin=spin)
    options = "charge_spin 1.0 2.0" if explicit else ""
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(spin_commands(data_file, spin_model, "deepspin", options))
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
