# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 graph inference with folded periodic images and MPI ghost forces."""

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
    check_graph_mpi,
    check_water,
    remove_test_files,
    require_backend,
    requires_mpi,
    run_mpi_pair_runner,
)
from write_lmp_data import (
    write_lmp_data,
)

infer = Path(__file__).parents[2] / "tests" / "infer"
pb_file = infer / "deeppot_dpa1_graph.pt2"
pb_file_pairexcl = infer / "deeppot_dpa1_pairexcl_graph.pt2"
pb_file_pairexcl_none = infer / "deeppot_dpa1_pairexcl_none.pt2"
data_file = Path(__file__).with_name("data_dpa1_graph_pt2.lmp")
data_file_empty_subdomain = Path(__file__).with_name(
    "data_dpa1_graph_pt2_empty_subdomain.lmp"
)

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
    write_lmp_data(box, coord, type_OH, data_file)
    write_lmp_data(
        np.array([0, 30, 0, 13, 0, 13, 0, 0, 0]),
        coord,
        type_OH,
        data_file_empty_subdomain,
    )


def teardown_module() -> None:
    remove_test_files(data_file, data_file_empty_subdomain)


@pytest.fixture(scope="module")
def reference() -> dict[str, np.ndarray]:
    return read_expected_ref(pb_file.with_suffix(".expected"))["pbc"]


def test_pair_deepmd(reference: dict[str, np.ndarray]) -> None:
    check_water(data_file, pb_file, reference)


def test_pair_style_reload(tmp_path: Path, reference: dict[str, np.ndarray]) -> None:
    """A repeated pair_style replaces the driving model and retains pair_coeff."""
    expected_e = reference["expected_e"].sum()
    expected_f = reference["expected_f"].reshape(-1, 3)
    other = pb_file.with_name("deeppot_sea.pt2")
    if not other.is_file():
        pytest.skip("deeppot_sea.pt2 not generated")
    reversed_types = tmp_path / "water.lmp"
    write_lmp_data(box, coord, 3 - type_OH, reversed_types)
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(reversed_types, atom_map="yes"))
        lmp.command(f"pair_style deepmd {other} {pb_file} out_freq 0")
        lmp.command("pair_coeff * * H O")
        lmp.command("run 0")
        first = lmp.get_thermo("pe")
        lmp.command(f"pair_style deepmd {pb_file}")
        lmp.command("run 0")
        assert first != pytest.approx(expected_e)
        assert lmp.get_thermo("pe") == pytest.approx(expected_e)
        forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
        np.testing.assert_allclose(forces, expected_f, rtol=1e-6, atol=1e-12)


@requires_mpi
def test_pair_deepmd_mpi_dpa1_graph_matches_single_rank(
    reference: dict[str, np.ndarray],
) -> None:
    """Verify the distributed result against both independent references."""
    out = check_graph_mpi(data_file, pb_file, virial_rtol=0)
    assert out["pe"] == pytest.approx(reference["expected_e"].sum(), rel=0, abs=1e-8)
    np.testing.assert_allclose(
        out["forces"], reference["expected_f"].reshape(-1, 3), atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        -out["virials"][:, [0, 6, 7, 3, 1, 8, 4, 5, 2]] / constants.nktv2p,
        reference["expected_v"].reshape(-1, 9),
        atol=1e-8,
        rtol=0,
    )


@requires_mpi
def test_pair_deepmd_mpi_dpa1_graph_empty_subdomain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The right slab owns no atoms and still receives periodic ghosts."""
    # A destination-major graph omits the identity edge permutation.
    monkeypatch.setenv("AOTI_RUNTIME_CHECK_INPUTS", "1")
    check_graph_mpi(data_file_empty_subdomain, pb_file, virial_rtol=0)


@requires_mpi
@pytest.mark.skipif(
    not pb_file_pairexcl.exists(),
    reason="gen_dpa1_pairexcl.py .pt2 fixtures not generated",
)
def test_pair_deepmd_mpi_dpa1_pairexcl_graph_matches_single_rank() -> None:
    """Excluding O-H pairs must change the fixed-weight result."""
    out = check_graph_mpi(data_file, pb_file_pairexcl, virial_rtol=0)
    baseline = run_mpi_pair_runner(
        Path(__file__).with_name("run_mpi_pair_deepmd_dpa3_pt2.py"),
        data_file,
        pb_file_pairexcl_none,
        timeout=600,
    )
    assert abs(out["pe"] - baseline["pe"]) > 1e-6
