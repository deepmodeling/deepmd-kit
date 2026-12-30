# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit conversion of deviations for models with frame and atomic parameters."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases import (
    water,
)
from . import (
    constants,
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
