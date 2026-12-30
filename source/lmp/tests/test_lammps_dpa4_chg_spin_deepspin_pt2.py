# SPDX-License-Identifier: LGPL-3.0-or-later
"""Charge and spin conditioning of the native-spin DPA4 graph pair style."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
from dpa4_spin_harness import (
    HBAR_METAL,
    spin_commands,
)
from expected_ref import (
    read_expected_ref,
)
from lammps import lammps as Lammps
from lammps_test_utils import (
    require_backend,
)
from write_lmp_data import (
    write_lmp_data_spin,
)

pb_file = (
    Path(__file__).parents[2] / "tests" / "infer" / "deeppot_dpa4_spin_chgspin.pt2"
)
box = np.array([0, 13, 0, 13, 0, 13, 0, 0, 0])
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
    require_backend("ENABLE_PYTORCH", "PyTorch")
    if not pb_file.exists():
        pytest.skip(f"Missing {pb_file.name}")
    refs = read_expected_ref(pb_file.with_suffix(".expected"))
    default = refs["lammps_default"]["expected_e"].sum()
    target = refs["lammps_explicit"]["expected_e"].sum()
    assert abs(target - default) > 1e-6
    reference = refs["lammps_explicit" if explicit else "lammps_default"]
    data_file = tmp_path / "spin.lmp"
    write_lmp_data_spin(box, coord, spin, type_NiO, data_file)
    options = "charge_spin 1.0 2.0" if explicit else ""
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(spin_commands(data_file, pb_file, "deepspin", options))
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
