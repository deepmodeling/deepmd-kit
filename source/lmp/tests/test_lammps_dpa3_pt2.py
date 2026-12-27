# SPDX-License-Identifier: LGPL-3.0-or-later
"""Test LAMMPS with .pt2 (AOTInductor) DPA3 model.

Mirrors test_lammps_pt2.py (se_e2_a) but for the DPA3 descriptor.
Reference values from source/tests/infer/gen_dpa3.py / C++ test.
"""

import os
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
    CENTROID_ORDER,
    atomic_lammps_commands,
    check_water,
    requires_mpi,
    run_mpi_pair_runner,
    write_water_data_variants,
)
from write_lmp_data import (
    write_lmp_data,
)

pb_file = Path(__file__).parent.parent.parent / "tests" / "infer" / "deeppot_dpa3.pt2"
# Multi-rank-capable variant (use_loc_mapping=False; carries the
# nested forward_lower_with_comm.pt2 artifact). Produced alongside
# deeppot_dpa3.pt2 by source/tests/infer/gen_dpa3.py.
pb_file_mpi = (
    Path(__file__).parent.parent.parent / "tests" / "infer" / "deeppot_dpa3_mpi.pt2"
)
# Same as deeppot_dpa3_mpi.pt2 but with model-level pair_exclude_types=[[0,1]]
# (identical weights). Used to check that model-level exclusion survives the
# dense multi-rank (run_model_with_comm) path; deeppot_dpa3_mpi.pt2 is its
# no-exclusion baseline. Produced by source/tests/infer/gen_dpa3.py.
pb_file_pairexcl_mpi = (
    Path(__file__).parent.parent.parent
    / "tests"
    / "infer"
    / "deeppot_dpa3_pairexcl_mpi.pt2"
)
ref_file = (
    Path(__file__).parent.parent.parent / "tests" / "infer" / "deeppot_dpa3.expected"
)
data_file = Path(__file__).parent / "data_dpa3_pt2.lmp"
data_file_si = Path(__file__).parent / "data_dpa3_pt2.si"
data_type_map_file = Path(__file__).parent / "data_type_map_dpa3_pt2.lmp"
# Elongated-box variant for the empty-subdomain MPI test: x is
# extended to 30 Å while atoms remain in x ∈ [0.25, 12.83]. Combined
# with ``processors 2 1 1`` this leaves rank 1 (x ≥ 15) with zero
# local atoms — a corner case the comm-dispatch path must handle
# without crashing or producing wrong forces.
data_file_empty_subdomain = Path(__file__).parent / "data_dpa3_pt2_empty_subdomain.lmp"
data_file_null_type = Path(__file__).parent / "data_dpa3_pt2_null_type.lmp"
data_file_null_isolated = Path(__file__).parent / "data_dpa3_pt2_null_isolated.lmp"
data_file_all_null_rank = Path(__file__).parent / "data_dpa3_pt2_all_null_rank.lmp"
NULL_ARGS = ["--pair-coeff", "* * O H NULL", "--mass3", "5.0"]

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
type_HO = np.array([2, 1, 1, 2, 1, 1])


def setup_module() -> None:
    if os.environ.get("ENABLE_PYTORCH", "1") != "1":
        pytest.skip(
            "Skip test because PyTorch support is not enabled.",
        )
    global references, expected_e, expected_f, expected_v
    references = read_expected_ref(ref_file)
    expected_e = references["pbc"]["expected_e"].sum()
    expected_f = references["pbc"]["expected_f"].reshape(-1, 3)
    # LAMMPS reports the negative virial in centroid stress order.
    expected_v = -references["pbc"]["expected_v"].reshape(-1, 9)[:, CENTROID_ORDER]
    write_water_data_variants(
        box, coord, type_OH, type_HO, data_file, data_type_map_file, data_file_si
    )
    # Elongated x-axis; atoms unchanged. With ``processors 2 1 1`` the
    # split is at x = 15 Å and rank 1 owns x ≥ 15, which is empty.
    box_empty_subdomain = np.array([0, 30, 0, 13, 0, 13, 0, 0, 0])
    write_lmp_data(box_empty_subdomain, coord, type_OH, data_file_empty_subdomain)
    # IDs 7 and 8 straddle the x = 6.5 Å partition. The same initial
    # positions serve the static and migrating NULL-atom tests.
    type_null = np.append(type_OH, [3, 3])
    coord_null = np.vstack([coord, [5.5, 6.0, 6.0], [7.5, 7.0, 7.0]])
    write_lmp_data(box, coord_null, type_null, data_file_null_type)
    # The ghost cutoff includes the 2 Å skin in addition to the 6 Å cutoff.
    # Keep ID 7 at least 9 Å from every face, including periodic images.
    box_isolated = np.array([0, 36, 0, 18, 0, 18, 0, 0, 0])
    write_lmp_data(
        box_isolated,
        np.vstack([coord, [9.0, 9.0, 9.0]]),
        np.append(type_OH, 3),
        data_file_null_isolated,
    )
    # Only NULL atoms lie on the right of the x = 15 Å partition.
    write_lmp_data(
        box_empty_subdomain,
        np.vstack([coord, [20.0, 6.5, 6.5], [25.0, 6.5, 6.5]]),
        type_null,
        data_file_all_null_rank,
    )


def teardown_module() -> None:
    for f in [
        data_file,
        data_type_map_file,
        data_file_si,
        data_file_empty_subdomain,
        data_file_null_type,
        data_file_null_isolated,
        data_file_all_null_rank,
    ]:
        if f.exists():
            os.remove(f)


@pytest.mark.parametrize("section", ["pbc", "nopbc"])
@pytest.mark.parametrize(
    ("data", "units", "coeff"),
    [
        (data_file, "metal", "* *"),
        (data_type_map_file, "metal", "* * H O"),
        (data_file, "real", "* *"),
        (data_file_si, "si", "* *"),
    ],
    ids=["metal", "type-map", "real", "si"],
)
def test_pair_deepmd(section: str, data: Path, units: str, coeff: str) -> None:
    check_water(
        data,
        pb_file,
        references[section],
        units=units,
        coeff=coeff,
        boundary="p p p" if section == "pbc" else "f f f",
    )


@pytest.mark.parametrize("model", [pb_file, pb_file_mpi])
def test_pair_deepmd_no_atom_map_fails_fast(model: Path) -> None:
    """Neither archive can resolve periodic ghosts without an atom map on one rank."""
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(data_file, atom_map="no"))
        lmp.command(f"pair_style deepmd {model.resolve()}")
        lmp.command("pair_coeff * *")
        with pytest.raises(Exception, match="atom_modify map yes"):
            lmp.command("run 0")


def test_pair_deepmd_with_comm() -> None:
    """The dual archive uses its regular program on a single rank."""
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(atomic_lammps_commands(data_file, atom_map="yes"))
        lmp.command(f"pair_style deepmd {pb_file_mpi.resolve()}")
        lmp.command("pair_coeff * *")
        lmp.command("run 0")
        assert lmp.get_thermo("pe") == pytest.approx(expected_e)
        assert np.array(lmp.gather_atoms("f", 1, 3)) == pytest.approx(
            expected_f.ravel()
        )


def _run_mpi_subprocess(
    extra_args: list[str] | None = None,
    nprocs: int = 2,
    data_path: Path | None = None,
    processors: str | None = None,
    runner_args: list[str] | None = None,
    pb_path: Path | None = None,
    capture: bool = False,
) -> dict:
    """Helper: invoke run_mpi_pair_deepmd_dpa3_pt2.py under
    ``mpirun -n <nprocs>`` and return
    ``{"pe": float, "forces": (n, 3) array, "virials": (n, 9) array}``.

    With ``nprocs == 1`` the runner is invoked with ``--processors 1 1 1``
    so the C++ side sees ``nswap == 0`` and routes to the regular
    (single-rank) artifact of the dual-artifact .pt2 — useful as a
    same-archive reference for multi-rank comparisons.

    ``data_path`` (default ``data_file``) selects the LAMMPS data file —
    the empty-subdomain test points at a non-default elongated-box file.

    ``processors`` overrides the runner's default decomposition string
    (``"2 1 1"``); used by the ``test_*_decomposition`` variants to
    exercise 2D / 3D processor grids (Px*Py*Pz must equal nprocs).
    """
    return run_mpi_pair_runner(
        Path(__file__).parent / "run_mpi_pair_deepmd_dpa3_pt2.py",
        data_path or data_file,
        pb_path or pb_file_mpi,
        nprocs=nprocs,
        processors=processors,
        extra_args=extra_args,
        runner_args=runner_args,
        capture=capture,
        timeout=600,
    )


@pytest.fixture(scope="module")
def two_rank_result() -> dict:
    """Initial frame shared by the reference and exclusion checks."""
    return _run_mpi_subprocess()


def _check_atomic_rows(result: dict, null_count: int) -> None:
    """IDs after the six real atoms have zero force and virial."""
    for key, width in (("forces", 3), ("virials", 9)):
        assert result[key].shape == (len(coord) + null_count, width)
        if null_count:
            np.testing.assert_array_equal(result[key][len(coord) :], 0.0)


def _check_initial_frame(result: dict, null_count: int = 0) -> None:
    """Compare the ID-ordered real atoms with the independent DPA3 reference."""
    assert result["pe"] == pytest.approx(expected_e, rel=0, abs=1e-8)
    np.testing.assert_allclose(
        result["forces"][: len(coord)], expected_f, atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        result["virials"][: len(coord)] / constants.nktv2p,
        expected_v,
        atol=1e-8,
        rtol=0,
    )
    _check_atomic_rows(result, null_count)


@requires_mpi
def test_pair_deepmd_mpi_dpa3(two_rank_result: dict) -> None:
    """The two-rank model exchanges features and their energy gradients."""
    _check_initial_frame(two_rank_result)


@requires_mpi
@pytest.mark.skipif(
    not pb_file_pairexcl_mpi.exists(),
    reason="gen_dpa3.py pair-exclude .pt2 fixture not generated",
)
def test_pair_deepmd_mpi_dpa3_pairexcl_matches_single_rank(
    two_rank_result: dict,
) -> None:
    """Model-level ``pair_exclude_types`` must survive the dense multi-rank
    (with-comm) path (cell 3).

    DPA3 is message-passing, so ``use_loc_mapping=False`` routes multi-rank
    through ``run_model_with_comm`` (the dense with-comm lower).  Decision
    #18/A4 removed exclusion from the exported lower, so it must be applied at
    the C++ ingestion seam (``applyPairExclusionNlist``) on THIS path too --
    otherwise a message-passing model with ``pair_exclude_types`` silently
    includes excluded pairs multi-rank (multi-rank != single-rank).

    Two checks:
      1. MP (``-n 2``) ≡ SP (``-n 1``) on the excluded archive.
      2. The excluded run differs from the SAME-weights no-exclusion baseline
         (``deeppot_dpa3_mpi.pt2``), so a silently-dropped exclusion on BOTH
         ranks cannot pass check 1 trivially.
    """
    out_mpi = _run_mpi_subprocess(nprocs=2, pb_path=pb_file_pairexcl_mpi)
    out_ref = _run_mpi_subprocess(nprocs=1, pb_path=pb_file_pairexcl_mpi)
    np.testing.assert_allclose(out_mpi["forces"], out_ref["forces"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        out_mpi["virials"], out_ref["virials"], atol=1e-8, rtol=0
    )
    assert out_mpi["pe"] == pytest.approx(out_ref["pe"], rel=1e-8, abs=1e-10)

    # Exclusion must be ACTIVE on the with-comm path: energy must differ from
    # the same-weights no-exclusion baseline (O-H pairs dropped).
    out_none = two_rank_result
    assert abs(out_mpi["pe"] - out_none["pe"]) > 1e-6, (
        "pair_exclude_types had no effect on the dense multi-rank path "
        f"(|E_excl - E_none| = {abs(out_mpi['pe'] - out_none['pe']):.2e})"
    )


@requires_mpi
def test_pair_deepmd_mpi_no_with_comm_fails_fast() -> None:
    """Cell B-mr: use_loc_mapping=True (no with-comm artifact) under
    ``mpirun -n 2``.  Multi-rank dispatch cannot use the regular path
    (mapping is unreliable across ranks) and there is no with-comm
    artifact to fall back to.  Must fail-fast with a message naming
    ``use_loc_mapping=False`` as the user-facing fix.
    """
    out = _run_mpi_subprocess(pb_path=pb_file, capture=True)
    assert out["returncode"] != 0, (
        "Expected subprocess to fail-fast for "
        "use_loc_mapping=True .pt2 + multi-rank, but it exited 0."
    )
    combined = out["stdout"] + out["stderr"]
    assert "use_loc_mapping=False" in combined, (
        "Expected error message mentioning use_loc_mapping=False, got:\n"
        + combined[-500:]
    )


@requires_mpi
def test_pair_deepmd_mpi_no_atom_map() -> None:
    """Cell D-mr: use_loc_mapping=False (with-comm artifact present)
    under ``mpirun -n 2`` WITHOUT ``atom_modify map yes``.  Multi-rank
    dispatch routes to the with-comm artifact whose graph fills ghost
    features via ``border_op`` and does not consume the mapping tensor
    — so atom-map is not required.  Forces must match the same baseline
    as the with-atom-map multi-rank run (cell C-mr).
    """
    out = _run_mpi_subprocess(runner_args=["--no-atom-map"])
    assert out["pe"] == pytest.approx(expected_e)
    for ii in range(6):
        np.testing.assert_allclose(
            out["forces"][ii],
            expected_f[ii],
            atol=1e-8,
            rtol=0,
        )


@requires_mpi
@pytest.mark.parametrize("exchange", [False, True], ids=["real", "null_exchange"])
def test_pair_deepmd_mpi_dpa3_nlist_rebuild(exchange: bool) -> None:
    """Match three rebuilds to the real-atom trajectory on a single rank."""
    trajectory = ["--nsteps", "3", "--neigh-every", "1"]
    options = []
    if exchange:
        # The same seed gives IDs 1 through 6 the same thermal velocities.
        # Only the two-rank system includes the two migrating NULL atoms.
        trajectory.extend(["--real-temp", "10000"])
        options = [*NULL_ARGS, "--check-null", "exchange"]
    out_mpi = _run_mpi_subprocess(
        data_path=data_file_null_type if exchange else data_file,
        runner_args=[*trajectory, *options],
    )
    out_ref = _run_mpi_subprocess(nprocs=1, runner_args=trajectory)
    for key in ("forces", "virials"):
        np.testing.assert_allclose(
            out_mpi[key][: len(coord)], out_ref[key], atol=1e-6, rtol=1e-6
        )
    assert out_mpi["pe"] == pytest.approx(out_ref["pe"], rel=1e-8, abs=1e-10)
    _check_atomic_rows(out_mpi, 2 if exchange else 0)


@requires_mpi
def test_pair_deepmd_mpi_dpa3_empty_subdomain() -> None:
    """Multi-rank DPA3 with one rank owning zero local atoms.

    Runs 5 MD steps with ``neigh_modify every 100`` so the nlist is
    rebuilt only once (at step 0, ago=0) and the next 4 force
    evaluations exercise the cached ``mapping_tensor`` /
    ``firstneigh_tensor`` path (PR 5407 caching) under empty
    subdomain. Atoms move ~0 (v=0 default) so positions only differ
    by tiny round-off, but the C++ dispatch path with cached state
    on rank 1 (which has nloc=0) must still produce correct
    cross-rank forces.

    Uses a 30 x 13 x 13 box with all six atoms clustered in x in
    [0.25, 12.83]. Under ``processors 2 1 1`` the split is at x = 15
    so rank 1 owns an empty subdomain. The comm-dispatch path must
    still produce correct forces and virial (compared against a
    same-archive single-rank reference of the same trajectory).

    This catches: zero-length send/recv lists in the comm tensors,
    division-by-zero in nlocal-dependent reshapes, silent drop of a
    rank's contribution when it has no atoms to evaluate, AND
    cache-hit (ago>0) bugs specific to the empty-subdomain rank.
    """
    runner_args = ["--neigh-every", "100"]
    out_mpi = _run_mpi_subprocess(
        nprocs=2,
        data_path=data_file_empty_subdomain,
        extra_args=["--nsteps", "5"],
        runner_args=runner_args,
    )
    out_ref = _run_mpi_subprocess(
        nprocs=1,
        data_path=data_file_empty_subdomain,
        extra_args=["--nsteps", "5"],
        runner_args=runner_args,
    )
    np.testing.assert_allclose(
        out_mpi["forces"], out_ref["forces"], atol=1e-6, rtol=1e-6
    )
    np.testing.assert_allclose(
        out_mpi["virials"], out_ref["virials"], atol=1e-6, rtol=1e-6
    )
    assert out_mpi["pe"] == pytest.approx(out_ref["pe"], rel=1e-8, abs=1e-10)


@requires_mpi
@pytest.mark.parametrize(
    "nprocs,processors",
    [
        # 2D ``2 2 1`` is omitted: ``8 @ 2 2 2`` already exercises 2D
        # face exchange (it's a superset, in 3D), so the 2D-only case
        # is redundant. The two kept variants give complementary
        # coverage: 1D-deep sendlist chains vs 3D border exchange.
        (4, "4 1 1"),  # 1D-deep chain; sendlist depth = 3 (each pair is 1+2 swaps)
        (8, "2 2 2"),  # 3D decomposition; full xyz border exchange
    ],
)
def test_pair_deepmd_mpi_dpa3_decomposition(nprocs: int, processors: str) -> None:
    """Check deeper send chains and three-dimensional exchanges with empty ranks."""
    out = _run_mpi_subprocess(nprocs=nprocs, processors=processors)
    _check_initial_frame(out)


@requires_mpi
def test_pair_deepmd_mpi_dpa3_null_type() -> None:
    """NULL atoms in the halo leave the six-atom reference unchanged."""
    out = _run_mpi_subprocess(data_path=data_file_null_type, runner_args=NULL_ARGS)
    _check_initial_frame(out, null_count=2)


@requires_mpi
@pytest.mark.parametrize(
    ("data", "null_count", "checks"),
    [
        pytest.param(
            data_file_null_isolated, 1, ["--check-null", "isolated"], id="isolated"
        ),
        pytest.param(data_file_all_null_rank, 2, [], id="all_null_rank"),
    ],
)
def test_pair_deepmd_mpi_dpa3_null_partition(
    data: Path, null_count: int, checks: list[str]
) -> None:
    """A NULL outside the halo and a rank with only NULLs both match one rank."""
    out_mpi = _run_mpi_subprocess(data_path=data, runner_args=[*NULL_ARGS, *checks])
    out_ref = _run_mpi_subprocess(nprocs=1, data_path=data, runner_args=NULL_ARGS)
    _check_atomic_rows(out_mpi, null_count)
    for key in ("forces", "virials"):
        np.testing.assert_allclose(out_mpi[key], out_ref[key], atol=1e-8, rtol=0)
    assert out_mpi["pe"] == pytest.approx(out_ref["pe"], rel=0, abs=1e-8)
