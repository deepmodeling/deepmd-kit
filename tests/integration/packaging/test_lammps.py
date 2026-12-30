# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise the installed wheel's LAMMPS plugin with a frozen water model."""

import os
import subprocess
import sys
from pathlib import (
    Path,
)

import pytest

from ...cases.paths import (
    DEPLOYMENT_INPUTS,
)


@pytest.mark.skipif(
    os.environ.get("CIBUILDWHEEL") != "1", reason="Requires the installed LAMMPS wheel"
)
def test_lammps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deepmd.cli.main import (
        main,
    )
    from deepmd.dpmodel.serialization import (
        load_dp_model,
    )
    from deepmd.export.serialization import (
        deserialize_to_file,
    )
    from deepmd.resources import (
        resource,
    )

    monkeypatch.chdir(tmp_path)
    main(["skills", "example", "water"])
    water = tmp_path / "water"
    data = load_dp_model(str(DEPLOYMENT_INPUTS / "deeppot_sea.yaml"))
    deserialize_to_file(str(water / "model.pt2"), data, do_atomic_virial=True)
    # Continue from the packaged static frame to exercise a second force call.
    subprocess.run(
        ["lmp", "-var", "tag", "static", "-log", "static.log"],
        cwd=water,
        input=(
            "include deployment/lammps/in.lammps\n"
            "velocity all create 330.0 23456789\n"
            "fix integrate all nve\n"
            "timestep 0.0005\n"
            "run 1\n"
        ),
        text=True,
        check=True,
    )
    checker = resource("_skills") / "lammps-deepmd/assets/check_water.py"
    subprocess.run(
        [sys.executable, checker, "model.pt2", "static"], cwd=water, check=True
    )
