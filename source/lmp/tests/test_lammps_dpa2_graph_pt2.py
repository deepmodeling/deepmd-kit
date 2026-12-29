# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 graph inference and per-layer ghost exchange in LAMMPS."""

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
    check_empty_graph_rank,
    check_graph_mpi,
    check_water,
    remove_test_files,
    require_backend,
    requires_mpi,
)
from write_lmp_data import (
    write_lmp_data,
)

infer = Path(__file__).parents[2] / "tests" / "infer"
pb_file = infer / "deeppot_dpa2_graph.pt2"
pb_aparam_file = infer / "deeppot_dpa2_graph_aparam.pt2"
nlist_ref_file = infer / "deeppot_dpa2_graph_nlist_ref.pt2"
data_file = Path(__file__).with_name("data_dpa2_graph_pt2.lmp")
data_file_empty_subdomain = Path(__file__).with_name(
    "data_dpa2_graph_pt2_empty_subdomain.lmp"
)
data_file_empty_rank = Path(__file__).with_name("data_dpa2_graph_pt2_empty_rank.lmp")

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
type_OH = np.array([1, 2, 2, 1, 2, 2])


def setup_module() -> None:
    require_backend("ENABLE_PYTORCH", "PyTorch")
    assert pb_file.is_file(), f"Missing graph archive from gen_dpa2.py: {pb_file}"
    for path, width in (
        (data_file, 13),
        (data_file_empty_subdomain, 30),
        (data_file_empty_rank, 90),
    ):
        cell = box.copy()
        cell[1] = width
        write_lmp_data(cell, coord, type_OH, path)


def teardown_module() -> None:
    remove_test_files(data_file, data_file_empty_subdomain, data_file_empty_rank)


def test_pair_deepmd() -> None:
    """Check all outputs and the convention-independent dense-list quantities."""
    reference = read_expected_ref(pb_file.with_suffix(".expected"))["pbc"]
    energy, ids, forces = check_water(data_file, pb_file, reference)
    # The graph and dense programs partition the total virial differently.
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(data_file, atom_map="yes"))
        lmp.command(f"pair_style deepmd {nlist_ref_file.resolve()}")
        lmp.command("pair_coeff * *")
        lmp.command("run 0")
        np.testing.assert_array_equal(ids, lmp.numpy.extract_atom("id")[: len(ids)])
        assert energy == pytest.approx(lmp.get_thermo("pe"), rel=0, abs=1e-6)
        np.testing.assert_allclose(
            forces, lmp.gather_atoms("f", 1, 3), atol=1e-6, rtol=0
        )


@requires_mpi
def test_pair_deepmd_mpi_dpa2_graph_matches_single_rank() -> None:
    check_graph_mpi(data_file, pb_file)


@requires_mpi
@pytest.mark.parametrize("aparam", [False, True])
def test_pair_deepmd_mpi_dpa2_graph_empty_subdomain_matches_single_rank(
    aparam: bool,
) -> None:
    """Rank 1 owns no atoms but receives ghosts at the split and periodic seam."""
    args = ["--nsteps", "5", "--neigh-every", "100"]
    if aparam:
        args.extend(["--pair-extra", "aparam 0.25"])
    check_graph_mpi(
        data_file_empty_subdomain,
        pb_aparam_file if aparam else pb_file,
        extra_args=args,
    )


@requires_mpi
def test_pair_deepmd_mpi_dpa2_graph_empty_rank_does_not_silently_succeed() -> None:
    """The middle of three 30 A slabs lies outside every ghost cutoff."""
    check_empty_graph_rank(data_file_empty_rank, pb_file)
