# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise the installed wheel's LAMMPS plugin with a frozen water model."""

import os
import subprocess
from pathlib import (
    Path,
)

import pytest

from .common import (
    infer_path,
)


@pytest.mark.skipif(
    os.environ.get("CIBUILDWHEEL") != "1", reason="Requires the installed LAMMPS wheel"
)
def test_lammps(tmp_path: Path) -> None:
    from deepmd.dpmodel.serialization import (
        load_dp_model,
    )
    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
    )

    water = infer_path.resolve().parents[2] / "examples" / "water" / "lmp" / "water.lmp"
    data = load_dp_model(str(infer_path / "deeppot_sea.yaml"))
    deserialize_to_file(str(tmp_path / "model.pt2"), data, do_atomic_virial=True)
    subprocess.check_call(
        ["lmp", "-var", "water", str(water), "-in", str(infer_path / "in.test")],
        cwd=tmp_path,
    )
