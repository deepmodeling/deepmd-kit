# SPDX-License-Identifier: LGPL-3.0-or-later
"""Test LAMMPS model deviation with .pt2 (AOTInductor) models.

Uses model_devi_md0.pt2 and model_devi_md1.pt2 (two SE(A) models with different
seeds, fparam+aparam+default_fparam).  The generator records individual
predictions along with the C++ deviation statistics.
"""

from pathlib import (
    Path,
)

import constants
import numpy as np
import pytest
from expected_ref import (
    read_expected_ref,
)
from lammps import lammps as Lammps
from lammps_test_utils import (
    atomic_lammps_commands,
    require_backend,
)
from write_lmp_data import (
    write_lmp_data,
)

infer = Path(__file__).parents[2] / "tests" / "infer"
models = [infer / f"model_devi_md{i}.pt2" for i in range(2)]
# Coordinates and types — same coords as gen_model_devi.py
# type_map=["O"], so all atoms are type 1 in LAMMPS (1-indexed)
box = np.array([0, 13, 0, 13, 0, 13, 0, 0, 0])
coord = np.array(
    [
        [12.83, 2.56, 2.18],
        [12.09, 2.87, 2.74],
        [0.25, 3.32, 1.68],
        [3.36, 3.00, 1.81],
        [3.51, 2.51, 2.60],
        [4.27, 3.22, 1.56],
    ]
)
type_all = np.array([1, 1, 1, 1, 1, 1])

# fparam/aparam for the model_devi models (numb_fparam=1, numb_aparam=1)
fparam_val = 0.25852028
aparam_val = 0.25852028


@pytest.fixture(scope="module")
def reference() -> dict[str, np.ndarray]:
    require_backend("ENABLE_PYTORCH", "PyTorch")
    if not all(model.is_file() for model in models):
        pytest.skip("The model deviation archives were not generated")
    return read_expected_ref(infer / "model_devi.expected")["lammps"]


@pytest.mark.parametrize(
    ("units", "mode"),
    [
        ("metal", "default"),
        ("metal", "absolute"),
        ("real", "absolute"),
        ("metal", "relative"),
        ("real", "relative"),
        ("si", "relative"),
        ("metal", "relative_v"),
        ("real", "relative_v"),
        ("si", "relative_v"),
    ],
)
def test_pair_deepmd_model_devi(
    tmp_path: Path, reference: dict[str, np.ndarray], units: str, mode: str
) -> None:
    """Compare the driving model and deviation statistics on one frame."""
    data = tmp_path / "water.lmp"
    output = tmp_path / "deviation.out"
    distance_scale, energy_scale, pressure_scale = {
        "metal": (1.0, 1.0, constants.nktv2p),
        "real": (1.0, constants.ener_metal2real, constants.nktv2p_real),
        "si": (constants.dist_metal2si, constants.ener_metal2si, 1.0),
    }[units]
    force_scale = energy_scale / distance_scale
    write_lmp_data(box * distance_scale, coord * distance_scale, type_all, data)

    forces = np.stack((reference["f"], reference["f2"])).reshape(2, -1, 3)
    atomic = np.stack((reference["av"], reference["av2"])).reshape(2, -1, 9)
    virials = atomic.sum(axis=1) / len(coord)
    std_f = np.linalg.norm(forces.std(axis=0), axis=1)
    std_v = virials.std(axis=0)
    options = ""
    if mode == "relative":
        options = f"relative {force_scale}"
        std_f /= np.linalg.norm(forces.mean(axis=0), axis=1) + 1.0
    elif mode == "relative_v":
        options = f"relative_v {energy_scale}"
        std_v /= np.abs(virials.mean(axis=0)) + 1.0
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
            lmp.command("compute v all centroid/stress/atom NULL pair")
            lmp.command("compute total all reduce sum c_v[1]")
            lmp.command("thermo_style custom step pe c_total")
        lmp.command("run 0")
        energy = lmp.get_thermo("pe") / energy_scale
        assert energy == pytest.approx(reference["e"].item())
        force = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
        assert force / force_scale == pytest.approx(forces[0])
        if mode == "absolute":
            stress = np.array(lmp.gather("c_v", 1, 9)).reshape(-1, 9)
            order = [0, 4, 8, 3, 6, 7, 1, 2, 5]
            assert stress / (pressure_scale * energy_scale) == pytest.approx(
                -atomic[0][:, order]
            )

    # LAMMPS scales the deviation columns even for relative output. Compare
    # in model units so the absolute tolerance also resolves SI energies.
    md = np.loadtxt(output)
    md[1:4] /= energy_scale
    md[4:] /= force_scale
    assert md[7:] == pytest.approx(std_f)
    assert md[4] == pytest.approx(std_f.max())
    assert md[5] == pytest.approx(std_f.min())
    assert md[6] == pytest.approx(std_f.mean())
    assert md[1] == pytest.approx(std_v.max())
    assert md[2] == pytest.approx(std_v.min())
    assert md[3] == pytest.approx(np.sqrt(np.mean(std_v**2)))
