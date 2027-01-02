# SPDX-License-Identifier: LGPL-3.0-or-later
"""Feature exchange, ghost forces, exclusions and empty domains."""

from collections.abc import (
    Callable,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from tests.cases.data import (
    nio,
    water,
)
from tests.integration.lammps.fixtures.launch import (
    run_pair,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)
from tests.integration.lammps.fixtures.pair import (
    CENTROID_ORDER,
)
from tests.integration.lammps.fixtures.reference import reference_eval as reference_eval
from tests.integration.lammps.fixtures.systems import water_data as water_data
from tests.integration.lammps.fixtures.systems import (
    write_lmp_data,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)

pytestmark = pytest.mark.mpi
DPA3 = MODEL_DIR / "deeppot_dpa3_mpi.pt2"
NULL_ARGS = ["--pair-coeff", "* * O H NULL", "--mass3", "5.0"]


@pytest.fixture(scope="module")
def two_rank_result(water_data: dict[str, Path]) -> dict:
    """Unmasked initial frame shared by the decomposition and exclusion checks."""
    return run_pair(water_data["metal"], DPA3)


def _check_atomic_rows(result: dict, null_count: int) -> None:
    """IDs after the six real atoms have zero force and virial."""
    count = len(water.COORD)
    for key, width in (("forces", 3), ("virials", 9)):
        assert result[key].shape == (count + null_count, width)
        np.testing.assert_array_equal(result[key][count:], 0.0)


def _check_reference(result: dict, stem: str, null_count: int = 0) -> None:
    """Check the independent reference, sorted by atom ID."""
    ref = read_expected_ref(MODEL_DIR / f"deeppot_{stem}.expected")["pbc"]
    count = len(water.COORD)
    assert result["pe"] == pytest.approx(ref["expected_e"].sum(), rel=0, abs=1e-8)
    np.testing.assert_allclose(
        result["forces"][:count], ref["expected_f"].reshape(-1, 3), atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        result["virials"][:count],
        ref["expected_v"].reshape(-1, 9)[:, CENTROID_ORDER],
        atol=1e-8,
        rtol=0,
    )
    _check_atomic_rows(result, null_count)


def _compare_domains(
    data: Path,
    stem: str,
    *,
    args: list[str] | None = None,
    ranks: int = 2,
    virial_rtol: float | None = None,
) -> dict:
    """Run the same archive with and without cross-domain communication."""
    model = MODEL_DIR / f"deeppot_{stem}.pt2"
    single, multi = (run_pair(data, model, nprocs=n, args=args) for n in (1, ranks))
    if stem == "dpa3_mpi_fp32":
        # Single-precision feature exchange and GEMM accumulate rounding errors.
        assert multi["pe"] == pytest.approx(single["pe"], rel=1e-5, abs=1e-7)
        np.testing.assert_allclose(
            multi["forces"], single["forces"], atol=1e-4, rtol=1e-3
        )
        np.testing.assert_allclose(
            multi["virials"], single["virials"], atol=5e-4, rtol=1e-3
        )
    else:
        if virial_rtol is None:
            virial_rtol = 0 if stem in ("dpa1_graph", "dpa2") else 1e-8
        rel, absolute = (1e-12, 1e-12) if stem == "dpa2" else (1e-8, 1e-10)
        assert multi["pe"] == pytest.approx(single["pe"], rel=rel, abs=absolute)
        np.testing.assert_allclose(multi["forces"], single["forces"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            multi["virials"],
            single["virials"],
            atol=1e-8,
            rtol=virial_rtol,
        )
    return multi


@pytest.mark.parametrize(
    "stem", ["dpa1_graph", "dpa2_graph", "dpa2", "dpa3_mpi_fp32", "dpa4_graph"]
)
def test_ghost_exchange(water_data: dict[str, Path], stem: str) -> None:
    result = _compare_domains(water_data["metal"], stem)
    if stem == "dpa1_graph":
        _check_reference(result, stem)


def test_dpa1_pair_exclusion(water_data: dict[str, Path]) -> None:
    """Check the excluded graph against the independent periodic reference."""
    stem = "dpa1_pairexcl_graph"
    result = _compare_domains(water_data["metal"], stem, virial_rtol=0)
    ref = read_expected_ref(MODEL_DIR / f"deeppot_{stem}.expected")["pbc"]
    assert result["pe"] == pytest.approx(ref["energy"].item(), rel=0, abs=1e-8)
    np.testing.assert_allclose(
        result["forces"], ref["force"].reshape(-1, 3), atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        result["virials"].sum(axis=0),
        ref["virial"].reshape(9)[list(CENTROID_ORDER)],
        atol=1e-8,
        rtol=0,
    )


def test_dpa3_pair_exclusion(
    water_data: dict[str, Path],
    two_rank_result: dict,
    reference_eval: Callable[..., dict[str, np.ndarray]],
) -> None:
    """With no O-H edges, oxygen and hydrogen form independent graphs."""
    result = _compare_domains(water_data["metal"], "dpa3_pairexcl_mpi", virial_rtol=0)
    coord, types, box = water.water_inputs()
    energy = 0.0
    forces = np.empty_like(coord[0])
    virial = np.zeros(9)
    for element in (0, 1):
        selected = types[0] == element
        values = reference_eval(DPA3, coord[:, selected], box, types[0, selected])
        energy += values["energy"].item()
        forces[selected] = values["force"][0]
        virial += values["virial"].reshape(9)
    assert abs(energy - two_rank_result["pe"]) > 1e-6
    assert result["pe"] == pytest.approx(energy, rel=0, abs=1e-8)
    np.testing.assert_allclose(result["forces"], forces, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        result["virials"].sum(axis=0), virial[list(CENTROID_ORDER)], rtol=0, atol=1e-8
    )


@pytest.mark.parametrize("stem", ["dpa1_graph", "dpa2_graph", "dpa2_graph_aparam"])
def test_ghost_only_rank(
    tmp_path: Path, stem: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second slab receives periodic ghosts without owning any atoms."""
    data = tmp_path / "ghosts.lmp"
    box = water.BOX.copy()
    box[1] = 30
    write_lmp_data(box, water.COORD, water.TYPE_OH, data)
    if stem == "dpa1_graph":
        monkeypatch.setenv("AOTI_RUNTIME_CHECK_INPUTS", "1")
        _compare_domains(data, stem, args=["--partition", "ghosts"])
    else:
        args = ["--nsteps", "5", "--neigh-every", "100", "--partition", "ghosts"]
        if stem.endswith("_aparam"):
            args.extend(["--pair-extra", "aparam 0.25"])
        _compare_domains(data, stem, args=args)


@pytest.mark.parametrize("stem", ["dpa2_graph", "dpa4_graph", "dpa4_zbl_graph"])
def test_empty_rank_exchange(tmp_path: Path, stem: str) -> None:
    """The middle 30 Å slab receives neither atoms nor periodic ghosts."""
    data = tmp_path / "empty.lmp"
    box = water.BOX.copy()
    box[1] = 90
    if stem == "dpa4_zbl_graph":
        write_lmp_data(box, nio.ZBL_COORDS[0], nio.ATYPES + 1, data)
    else:
        write_lmp_data(box, water.COORD, water.TYPE_OH, data)
    _compare_domains(data, stem, args=["--partition", "empty"], ranks=3)


def test_zbl_close_pair(tmp_path: Path) -> None:
    """The 0.9 Å Ni pair straddles the slab boundary inside the 1.65 Å clamp."""
    data = tmp_path / "nio.lmp"
    positions = nio.ZBL_COORDS[0] + np.array([5.3, 0.0, 0.0])
    assert positions[0, 0] < water.BOX[1] / 2 < positions[1, 0]
    write_lmp_data(water.BOX, positions, nio.ATYPES + 1, data)
    _compare_domains(data, "dpa4_zbl_graph")


def test_message_passing(two_rank_result: dict) -> None:
    _check_reference(two_rank_result, "dpa3")


@pytest.mark.parametrize("ranks,grid", [(4, "4 1 1"), (8, "2 2 2")])
def test_multihop_and_3d_decomposition(
    water_data: dict[str, Path], ranks: int, grid: str
) -> None:
    result = run_pair(water_data["metal"], DPA3, nprocs=ranks, processors=grid)
    _check_reference(result, "dpa3")


def test_missing_exchange_program(water_data: dict[str, Path]) -> None:
    run_pair(
        water_data["metal"],
        MODEL_DIR / "deeppot_dpa3.pt2",
        diagnostic="no external-neighbor entry for this device",
    )


def test_exchange_without_owner_map(water_data: dict[str, Path]) -> None:
    """MPI fills ghost features without a single-rank atom map."""
    result = run_pair(water_data["metal"], DPA3, args=["--no-atom-map"])
    _check_reference(result, "dpa3")


@pytest.fixture(scope="module")
def null_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """IDs 7 and 8 straddle the 6.5 Å partition."""
    data = tmp_path_factory.mktemp("null") / "water.lmp"
    coord = np.vstack([water.COORD, [5.5, 6.0, 6.0], [7.5, 7.0, 7.0]])
    write_lmp_data(water.BOX, coord, np.append(water.TYPE_OH, [3, 3]), data)
    return data


def test_null_type(null_data: Path) -> None:
    _check_reference(run_pair(null_data, DPA3, args=NULL_ARGS), "dpa3", null_count=2)


@pytest.mark.parametrize("exchange", [False, True], ids=["real", "null_exchange"])
def test_neighbor_rebuild(
    water_data: dict[str, Path], null_data: Path, exchange: bool
) -> None:
    """Compare three rebuilds to the real-atom trajectory on one rank."""
    data = water_data["metal"]
    trajectory = ["--nsteps", "3", "--neigh-every", "1"]
    options = []
    if exchange:
        # Only the two-rank system contains migrating NULL atoms.
        trajectory.extend(["--real-temp", "10000"])
        options = [*NULL_ARGS, "--check-null", "exchange"]
    multi = run_pair(
        null_data if exchange else data, DPA3, args=[*trajectory, *options]
    )
    single = run_pair(data, DPA3, nprocs=1, args=trajectory)
    for key in ("forces", "virials"):
        np.testing.assert_allclose(
            multi[key][: len(water.COORD)], single[key], atol=1e-6, rtol=1e-6
        )
    assert multi["pe"] == pytest.approx(single["pe"], rel=1e-8, abs=1e-10)
    _check_atomic_rows(multi, 2 if exchange else 0)


@pytest.mark.parametrize("ghosts", [True, False])
def test_empty_partition(
    tmp_path: Path, ghosts: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ranks without centers still exchange features on cached steps."""
    data = tmp_path / "empty.lmp"
    cell = water.BOX.copy()
    cell[1] = 30 if ghosts else 64
    # The 6 Å cutoff and 2 Å skin leave the second slab empty after the shift.
    positions = water.COORD if ghosts else water.COORD + np.array([10.0, 0.0, 0.0])
    write_lmp_data(cell, positions, water.TYPE_OH, data)
    args = ["--nsteps", "5", "--neigh-every", "100"]
    single = run_pair(data, DPA3, nprocs=1, args=args)
    monkeypatch.setenv("AOTI_RUNTIME_CHECK_INPUTS", "1")
    args.extend(["--partition", "ghosts" if ghosts else "empty"])
    multi = run_pair(data, DPA3, args=args)
    for key in ("forces", "virials"):
        np.testing.assert_allclose(multi[key], single[key], atol=1e-6, rtol=1e-6)
    assert multi["pe"] == pytest.approx(single["pe"], rel=1e-8, abs=1e-10)


@pytest.mark.parametrize("isolated", [True, False], ids=["isolated", "all_null_rank"])
def test_null_partition(tmp_path: Path, isolated: bool) -> None:
    """Compare an isolated NULL atom and a rank owning only NULL atoms."""
    data = tmp_path / "null.lmp"
    if isolated:
        # ID 7 stays at least 9 Å from every face, beyond cutoff plus skin.
        cell = [0, 36, 0, 18, 0, 18, 0, 0, 0]
        padding = [[9.0, 9.0, 9.0]]
        checks = ["--check-null", "isolated"]
    else:
        cell = [0, 30, 0, 13, 0, 13, 0, 0, 0]
        padding = [[20.0, 6.5, 6.5], [25.0, 6.5, 6.5]]
        checks = ["--partition", "excluded"]
    types = np.append(water.TYPE_OH, [3] * len(padding))
    write_lmp_data(cell, np.vstack([water.COORD, padding]), types, data)
    multi = run_pair(data, DPA3, args=[*NULL_ARGS, *checks])
    single = run_pair(data, DPA3, nprocs=1, args=NULL_ARGS)
    _check_atomic_rows(multi, len(padding))
    for key in ("forces", "virials"):
        np.testing.assert_allclose(multi[key], single[key], atol=1e-8, rtol=0)
    assert multi["pe"] == pytest.approx(single["pe"], rel=0, abs=1e-8)
