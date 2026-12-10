# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import shutil
import subprocess
from pathlib import (
    Path,
)

import pytest

pth_file = Path(__file__).resolve().parents[2] / "tests/infer/fparam_aparam_default.pth"


@pytest.mark.parametrize("use_compute", [False, True])
def test_minimize_parameter_source(tmp_path, use_compute):
    if os.environ.get("ENABLE_PYTORCH", "1") != "1":
        pytest.skip("requires PyTorch model support")
    executable = shutil.which("lmp")
    if executable is None:
        pytest.skip("requires the LAMMPS executable")
    frame = "fparam_from_compute temperature" if use_compute else "fparam 0"
    commands = [
        "units metal",
        "atom_style atomic",
        "atom_modify map yes",
        "region box block 0 12 0 12 0 12",
        "create_box 1 box",
        "create_atoms 1 single 5 5 5",
        "create_atoms 1 single 6 5 5",
        "mass 1 16",
        "compute temperature all temp",
        f'pair_style deepmd "{pth_file.resolve()}" {frame} aparam 0.25852028',
        "pair_coeff * *",
        "run 0",
        'print "RUN_COMPLETED"',
        "minimize 0 1e-6 2 10",
    ]
    run = subprocess.run(
        [executable, "-log", "none"],
        input="\n".join(commands) + "\n",
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert "RUN_COMPLETED" in run.stdout.splitlines(), run.stdout
    if use_compute:
        assert run.returncode != 0
        assert (
            "Compute-derived model parameters are unsupported during minimization"
            in run.stdout + run.stderr
        )
    else:
        assert run.returncode == 0, run.stdout + run.stderr
