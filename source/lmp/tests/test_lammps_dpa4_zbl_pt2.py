# SPDX-License-Identifier: LGPL-3.0-or-later
"""LAMMPS graph inference for DPA4 with the analytical ZBL interaction."""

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
    check_empty_graph_rank,
    check_graph_mpi,
    remove_test_files,
    require_backend,
    requires_mpi,
)
from write_lmp_data import (
    write_lmp_data,
)

pb_file = Path(__file__).parents[2] / "tests" / "infer" / "deeppot_dpa4_zbl_graph.pt2"
data_file = Path(__file__).with_name("data_dpa4_zbl_pt2.lmp")
data_file_empty_rank = Path(__file__).with_name("data_dpa4_zbl_pt2_empty_rank.lmp")

box = np.array([0, 13, 0, 13, 0, 13, 0, 0, 0])
coord = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.9, 1.0, 1.0],
        [1.3, 1.8, 1.0],
        [0.4, 1.2, 1.6],
        [3.6, 2.0, 1.3],
        [3.4, 0.7, 1.7],
    ]
)
# Model ``type_map`` is ["Ni", "O"]; gen_dpa4_zbl.py's atype [0,0,0,1,1,1]
# -> LAMMPS types [1,1,1,2,2,2] under identity ``pair_coeff * *``.
type_NiO = np.array([1, 1, 1, 2, 2, 2])

# Close-pair variant for the 2-rank parity test: the SAME 6-atom geometry
# shifted along x so the 0.9 A Ni-Ni pair (below the 1.65 A frozen radius of
# its contact clamp) STRADDLES the ``processors 2 1 1`` boundary at
# lx/2 = 6.5.  Atom 0 lands at x = 6.3 (rank 0) and atom 1 at x = 7.2
# (rank 1), so the pair's analytical term and clamp read a ghost source --
# the load-bearing geometry.
_CLOSE_PAIR_X_SHIFT = 5.3
coord_close_pair = coord + np.array([_CLOSE_PAIR_X_SHIFT, 0.0, 0.0])
data_file_close_pair = Path(__file__).parent / "data_dpa4_zbl_close_pair_pt2.lmp"


def setup_module() -> None:
    require_backend("ENABLE_PYTORCH", "PyTorch")
    if not pb_file.is_file():
        pytest.skip(f"Missing {pb_file.name}")
    write_lmp_data(box, coord, type_NiO, data_file)
    write_lmp_data(box, coord_close_pair, type_NiO, data_file_close_pair)
    box_empty_rank = np.array([0, 90, 0, 13, 0, 13, 0, 0, 0])
    write_lmp_data(box_empty_rank, coord, type_NiO, data_file_empty_rank)


def teardown_module() -> None:
    remove_test_files(data_file, data_file_close_pair, data_file_empty_rank)


def test_pair_deepmd() -> None:
    """Compare the force and both atomic tallies for the same close pair."""
    ref = read_expected_ref(pb_file.with_suffix(".expected"))["lammps"]
    assert np.max(np.abs(ref["f"])) > 1e2
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(
            atomic_lammps_commands(data_file, atom_map="yes", masses=(58, 16))
        )
        lmp.commands_list(
            [
                f"pair_style deepmd {pb_file.resolve()}",
                "pair_coeff * *",
                "compute eatom all pe/atom pair",
                "compute v all centroid/stress/atom NULL pair",
                "compute totals all reduce sum c_eatom c_v[1]",
                "thermo_style custom step pe c_totals[1] c_totals[2]",
                "run 0",
            ]
        )
        assert lmp.get_thermo("pe") == pytest.approx(ref["e"].item(), rel=1e-10)
        np.testing.assert_allclose(
            lmp.gather_atoms("f", 1, 3), ref["f"], atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            lmp.gather("c_eatom", 1, 1), ref["ae"], atol=1e-8, rtol=0
        )
        stress = np.array(lmp.gather("c_v", 1, 9)).reshape(-1, 9)
        np.testing.assert_allclose(
            -stress / constants.nktv2p,
            ref["av"].reshape(-1, 9)[:, [0, 4, 8, 3, 6, 7, 1, 2, 5]],
            atol=1e-8,
            rtol=0,
        )
        lmp.command("run 1")


@requires_mpi
def test_pair_deepmd_mpi_dpa4_zbl_close_pair_parity() -> None:
    """Both the clamp and the ZBL term must see the type of the ghost."""
    lo, hi = sorted(coord_close_pair[:2, 0])
    assert lo < box[1] / 2 < hi
    check_graph_mpi(data_file_close_pair, pb_file)


@requires_mpi
def test_pair_deepmd_mpi_dpa4_zbl_empty_rank_does_not_silently_succeed() -> None:
    check_empty_graph_rank(data_file_empty_rank, pb_file)
