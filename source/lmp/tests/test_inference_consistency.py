# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare energy, forces and virial for the same periodic frame."""

import shutil
import subprocess
import sys
from pathlib import (
    Path,
)

import constants
import numpy as np
import pytest
from lammps_test_utils import (
    atomic_lammps_commands,
    require_backend,
)
from write_lmp_data import (
    write_lmp_data,
)


def test_inference_consistency(tmp_path):
    require_backend("ENABLE_PYTORCH", "PyTorch")
    executable = shutil.which("lmp")
    if executable is None:
        pytest.skip("requires the LAMMPS executable")
    from deepmd.infer import (
        DeepPot,
    )

    model = Path(__file__).resolve().parents[2] / "tests/infer/deeppot_sea.pth"
    coords = np.array([[0.2, 2.5, 2.1], [12.3, 2.8, 2.2], [0.6, 3.3, 1.7]])
    types = np.array([0, 1, 1])
    cell = np.diag([13.0, 14.0, 15.0])
    energy, force, virial = DeepPot(str(model)).eval(coords, cell, types)
    data = tmp_path / "set.000"
    data.mkdir()
    np.savetxt(tmp_path / "type.raw", types, fmt="%d")
    np.save(data / "coord.npy", coords.reshape(1, -1))
    np.save(data / "box.npy", cell.reshape(1, -1))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "deepmd",
            "test",
            "-m",
            str(model),
            "-s",
            ".",
            "-d",
            "result",
        ],
        cwd=tmp_path,
        check=True,
        timeout=120,
    )
    for key, prediction in zip(("e", "f", "v"), (energy, force, virial), strict=True):
        assert np.isfinite(prediction).all(), key
        values = np.loadtxt(tmp_path / f"result.{key}.out", ndmin=2)
        np.testing.assert_allclose(
            values[:, values.shape[1] // 2 :].ravel(),
            prediction.ravel(),
            rtol=1e-6,
            atol=1e-7,
        )

    box = np.zeros(9)
    box[1:6:2] = cell.diagonal()
    system = tmp_path / "water.lmp"
    write_lmp_data(box, coords, types + 1, system)
    commands = [
        *atomic_lammps_commands(system, atom_map="yes"),
        f'pair_style deepmd "{model}"',
        "pair_coeff * *",
        "thermo_style custom step pe pxx pyy pzz pxy pxz pyz",
        "run 0",
        'print "$(pe) $(pxx) $(pyy) $(pzz) $(pxy) $(pxz) $(pyz)" file thermo',
        "write_dump all custom forces id fx fy fz modify sort id format float %.16g",
    ]
    run = subprocess.run(
        [executable, "-log", "none"],
        input="\n".join(commands) + "\n",
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    thermo = np.loadtxt(tmp_path / "thermo")
    forces = np.loadtxt(tmp_path / "forces", skiprows=9)
    np.testing.assert_allclose(thermo[0], energy.item(), rtol=1e-6)
    np.testing.assert_allclose(forces[:, 1:], force[0], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(
        thermo[1:] * np.linalg.det(cell) / constants.nktv2p,
        virial[0, [0, 4, 8, 1, 2, 5]],
        rtol=1e-6,
        atol=1e-7,
    )
