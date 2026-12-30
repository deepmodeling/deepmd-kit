# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare energy, forces and virial for the same periodic frame."""

import subprocess
import sys
from pathlib import (
    Path,
)

import constants
import numpy as np
from lammps import lammps as Lammps
from lammps_test_utils import (
    atomic_lammps_commands,
    require_backend,
    run_pressure,
)
from python_reference import (
    run_python_reference,
)
from write_lmp_data import (
    write_lmp_data,
)


def test_inference_consistency(tmp_path):
    require_backend("ENABLE_PYTORCH", "PyTorch")
    model = Path(__file__).resolve().parents[2] / "tests/infer/deeppot_sea.pth"
    coords = np.array([[0.2, 2.5, 2.1], [12.3, 2.8, 2.2], [0.6, 3.3, 1.7]])
    types = np.array([0, 1, 1])
    cell = np.diag([13.0, 14.0, 15.0])
    reference = run_python_reference(f"""
import numpy as np
from deepmd.infer import DeepPot

outputs = DeepPot({str(model)!r}).eval(
    np.array({coords.tolist()}), np.array({cell.tolist()}), {types.tolist()}
)
result = [value.tolist() for value in outputs]
""")
    energy, force, virial = map(np.asarray, reference)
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
    lmp = Lammps(cmdargs=["-log", "none", "-screen", "none"])
    try:
        lmp.commands_list(
            [
                *atomic_lammps_commands(system, atom_map="yes"),
                f'pair_style deepmd "{model}"',
                "pair_coeff * *",
            ]
        )
        pressure = run_pressure(lmp)
        np.testing.assert_allclose(lmp.get_thermo("pe"), energy.item(), rtol=1e-6)
        forces = np.ctypeslib.as_array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
        np.testing.assert_allclose(forces, force[0], rtol=1e-6, atol=1e-7)
    finally:
        lmp.close()
    np.testing.assert_allclose(
        pressure * np.linalg.det(cell) / constants.nktv2p,
        virial[0, [0, 4, 8, 1, 2, 5]],
        rtol=1e-6,
        atol=1e-7,
    )
