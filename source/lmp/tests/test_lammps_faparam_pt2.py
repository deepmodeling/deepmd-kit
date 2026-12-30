# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame and atom parameters for LAMMPS .pt2 models."""

from collections.abc import (
    Iterator,
)
from pathlib import (
    Path,
)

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
pt2_file = infer / "fparam_aparam_default.pt2"
pt2_file_no_default = infer / "fparam_aparam.pt2"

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
type_OH = np.array([1, 1, 1, 1, 1, 1])


@pytest.fixture
def lmp(tmp_path: Path) -> Iterator[Lammps]:
    require_backend("ENABLE_PYTORCH", "PyTorch")
    data_file = tmp_path / "data.lmp"
    write_lmp_data(box, coord, type_OH, data_file)
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as instance:
        instance.commands_list(atomic_lammps_commands(data_file, masses=(16,)))
        yield instance


@pytest.mark.parametrize(
    ("model", "frame"),
    [
        (pt2_file, ""),
        (pt2_file, "fparam 0.25852028"),
        (pt2_file_no_default, "fparam 0.25852028"),
    ],
)
def test_pair_deepmd_fparam_aparam(lmp: Lammps, model: Path, frame: str) -> None:
    """Explicit and default frame parameters yield the same energy and forces."""
    ref = read_expected_ref(pt2_file.with_suffix(".expected"))["default"]
    lmp.command(f"pair_style deepmd {model.resolve()} {frame} aparam 0.25852028")
    lmp.command("pair_coeff * *")
    lmp.command("run 0")
    assert lmp.get_thermo("pe") == pytest.approx(np.sum(ref["expected_e"]))
    ids = lmp.numpy.extract_atom("id")[: len(coord)]
    forces = lmp.numpy.extract_atom("f")[: len(coord)]
    assert forces == pytest.approx(ref["expected_f"].reshape(-1, 3)[ids - 1])
    lmp.command("run 1")


@pytest.mark.parametrize(
    ("model", "frame"), [(pt2_file, ""), (pt2_file_no_default, "fparam 0.1")]
)
def test_ttm_periodic_cell(
    lmp: Lammps, tmp_path: Path, model: Path, frame: str
) -> None:
    """An atom just below xlo samples the last x cell of a noncubic grid."""
    if not lmp.has_style("fix", "ttm"):
        pytest.skip("LAMMPS was built without fix ttm")
    temperatures = tmp_path / "grid.dat"
    temperatures.write_text("1 1 1 0.25\n2 1 1 0.5\n3 1 1 1.0\n")
    pair = f"pair_style deepmd {model.resolve()} {frame}"
    # Atom 3 moves from x = 0.25 to -0.05 before the next neighbor rebuild.
    lmp.commands_list(
        [
            "change_box all ortho",
            "unfix 1",
            "group moving id 3",
            "fix drift moving move linear -600 0 0 units box",
            f"fix grid moving ttm 12345 1 1 1 0.01 0 0 3 1 1 infile {temperatures}",
            f"{pair} ttm grid",
            "pair_coeff * *",
            "run 1",
        ]
    )
    energy = lmp.get_thermo("pe")
    assert lmp.numpy.extract_atom("x")[: len(coord), 0].min() == pytest.approx(-0.05)

    # The last cell has temperature one. Atoms outside the fix group receive zero.
    # Keep fix ttm alive: it adds forces but no potential energy, and some
    # LAMMPS versions leave its atom callbacks registered after unfix.
    lmp.commands_list(
        [
            "compute tagged moving property/atom type",
            f"{pair} aparam_from_compute tagged",
            "pair_coeff * *",
            "run 0",
        ]
    )
    assert energy == pytest.approx(lmp.get_thermo("pe"), abs=1e-10)
