# SPDX-License-Identifier: LGPL-3.0-or-later
"""Electronic thermodynamic outputs and energy reporting across MPI ranks."""

import os
import shutil
import subprocess
import sys
from pathlib import (
    Path,
)

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ENABLE_PYTORCH", "1") != "1",
    reason="Requires the PyTorch backend",
)


@pytest.fixture(scope="module")
def models(tmp_path_factory: pytest.TempPathFactory) -> dict[bool, Path]:
    """Freeze otherwise identical energy models with and without entropy."""
    import torch

    from deepmd.pt.model.model import (
        get_model,
    )

    root = tmp_path_factory.mktemp("electronic-thermo")
    paths = {}
    for enabled in (False, True):
        model = get_model(
            {
                "type_map": ["W"],
                "electronic_temperature": enabled,
                "descriptor": {
                    "type": "se_e2_a",
                    "sel": [8],
                    "rcut": 4.0,
                    "rcut_smth": 3.5,
                    "neuron": [8, 16],
                    "axis_neuron": 4,
                    "seed": 19,
                },
                "fitting_net": {
                    "type": "ener",
                    "neuron": [16, 16],
                    "numb_fparam": 1,
                    "seed": 19,
                },
            }
        ).eval()
        path = root / f"temperature_{enabled}.pth"
        torch.jit.save(torch.jit.script(model), str(path))
        paths[enabled] = path
    return paths


def run_lammps(
    workdir: Path, model: Path, ranks: int, first_x: int, mode: str, outputs: list[str]
) -> subprocess.CompletedProcess[str]:
    """Run an isolated LAMMPS process so native error paths are testable."""
    workdir.mkdir()
    commands = [
        "units metal",
        "atom_style atomic",
        "atom_modify map yes",
        f"processors {ranks} 1 1",
        "region box block 0 12 0 12 0 12",
        "create_box 1 box",
        f"create_atoms 1 single {first_x} 1 1",
        f"create_atoms 1 single {first_x + 2} 1 1",
        "mass 1 183.84",
        f'pair_style deepmd "{model}" fparam 700 {mode}',
        "pair_coeff * * W",
    ]
    commands += [
        f"compute thermo_{index} all deepmd/thermo {field}"
        for index, field in enumerate(outputs)
    ]
    scalars = ["pe", "pxx", "pyy", "pzz", "pxy", "pxz", "pyz"] + [
        f"c_thermo_{index}" for index, _ in enumerate(outputs)
    ]
    commands += [
        "thermo_style custom step " + " ".join(scalars),
        "run 0",
        'print "thermo_check ' + " ".join(f"$({name}:%.17g)" for name in scalars) + '"',
        "write_dump all custom forces.dump id fx fy fz modify sort id format float %.17g",
    ]
    (workdir / "in.thermo").write_text("\n".join(commands) + "\n")
    entrypoint = (
        "from lammps import lammps; "
        "lmp = lammps(cmdargs=['-log', 'none']); "
        "lmp.file('in.thermo'); lmp.finalize()"
    )
    launcher = []
    if ranks > 1:
        mpirun = shutil.which("mpirun")
        if mpirun is None:
            pytest.skip("MPI launcher unavailable")
        launcher = [mpirun, "-n", str(ranks)]
    return subprocess.run(
        [*launcher, sys.executable, "-c", entrypoint],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def read_results(
    run: subprocess.CompletedProcess[str], workdir: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Read scalar outputs and ordered forces from a successful simulation."""
    assert run.returncode == 0, run.stdout + run.stderr
    values = next(
        line.split()[1:]
        for line in run.stdout.splitlines()
        if line.startswith("thermo_check ")
    )
    forces = np.loadtxt(workdir / "forces.dump", skiprows=9)[:, 1:]
    return np.asarray(values, dtype=float), forces


@pytest.mark.parametrize("field", ["ele_entropy", "internal_energy"])
def test_unavailable_electronic_thermo(models, tmp_path, field) -> None:
    """A generic fparam model cannot supply electronic thermodynamics."""
    run = run_lammps(tmp_path / field, models[False], 1, 5, "", [field])
    assert run.returncode != 0
    output = run.stdout + run.stderr
    assert (
        "Electronic thermodynamic outputs require an electronic-temperature model"
        in output
        or "Electronic thermodynamic outputs require the DeePMD C++ API" in output
    )


def test_free_energy_with_generic_fparam(models, tmp_path) -> None:
    """A generic fparam model still supplies the ordinary potential energy."""
    workdir = tmp_path / "free_energy"
    run = run_lammps(workdir, models[False], 1, 5, "", ["free_energy"])
    values, _ = read_results(run, workdir)
    assert values[-1] == pytest.approx(values[0], rel=1e-12, abs=1e-10)


@pytest.mark.parametrize("ranks,first_x", [(1, 5), (2, 5), (2, 2)])
def test_electronic_thermo_accounting(models, tmp_path, ranks, first_x) -> None:
    """Switch only global energy and preserve forces, virials and MPI totals."""
    outputs = ["free_energy", "internal_energy", "ele_entropy"]
    baseline = tmp_path / "reference"
    run = run_lammps(baseline, models[True], 1, first_x, "", outputs)
    if "Electronic thermodynamic outputs require the DeePMD C++ API" in (
        run.stdout + run.stderr
    ):
        pytest.skip("Positive thermodynamic outputs require the DeePMD C++ API")
    reference, reference_forces = read_results(run, baseline)
    for mode in ("", "out_internal_energy"):
        workdir = tmp_path / (mode or "default")
        run = run_lammps(workdir, models[True], ranks, first_x, mode, outputs)
        values, forces = read_results(run, workdir)
        assert f"{ranks} by 1 by 1 MPI processor grid" in run.stdout
        if ranks == 2 and first_x == 2:
            assert any(
                line.startswith("Nlocal:") and "0 min" in line
                for line in run.stdout.splitlines()
            )
        pe, *_, free_energy, internal, entropy = values
        assert internal == pytest.approx(
            free_energy + 700 * entropy, rel=1e-12, abs=1e-10
        )
        assert pe == pytest.approx(
            internal if mode else free_energy, rel=1e-12, abs=1e-10
        )
        assert abs(internal - free_energy) > 1e-9
        np.testing.assert_allclose(values[1:], reference[1:], rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(forces, reference_forces, rtol=1e-8, atol=1e-9)
