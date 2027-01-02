# SPDX-License-Identifier: LGPL-3.0-or-later
"""Kokkos domain-decomposition regressions for graph energy models.

Multi-block models exchange halo features. Single-block models can use the
same partition to return ghost forces without exchanging model features.
"""

from dataclasses import (
    replace,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.deploy.package import (
    inspect,
)
from tests.integration.lammps.fixtures.launch import (
    kokkos_devices,
    run_mpi,
    run_pair,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
    check_halo_model,
)
from tests.integration.lammps.fixtures.systems import (
    write_lmp_data,
    write_migrating_lattice,
)
from tests.integration.lammps.kokkos.submissions import (
    observe_submissions,
    submissions,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)

pytestmark = [pytest.mark.kokkos, pytest.mark.mpi]


@pytest.mark.parametrize(
    ("fixture", "virtual"),
    [
        ("deeppot_dpa4c_canonical_multiblock", False),
        ("deeppot_dpa4c_canonical_multiblock", True),
        ("deeppot_dpa4_canonical", True),
        ("deeppot_dpa4_graph", False),
        ("deeppot_dpa4_graph", True),
    ],
)
def test_multiblock_halo_survives_neighbor_rebuild(
    tmp_path: Path, fixture: str, virtual: bool
) -> None:
    """Owned and ghost rows agree with one rank across rebuild and reuse."""
    model = MODEL_DIR / f"{fixture}.pt2"
    assert model.is_file(), f"Generate the multiblock fixture: {model}"
    check_halo_model(model)
    data = tmp_path / "lattice.lmp"
    write_migrating_lattice(
        data, MODEL_DIR / "deeppot_dpa4_canonical.expected", virtual=virtual
    )
    options = ["--pair-coeff", "* * O H NULL", "--mass3", "1"] if virtual else []
    single, parallel = (
        run_pair(
            data,
            model,
            nprocs=ranks,
            args=[
                "--kokkos",
                "--nsteps",
                "3",
                "--neigh-every",
                "2",
                "--check-halo-cadence",
                *options,
            ],
        )
        for ranks in (1, 2)
    )
    if virtual:
        np.testing.assert_array_equal(parallel["forces"][:, ::5], 0.0)
        np.testing.assert_array_equal(parallel["virials"][:, ::5], 0.0)
    assert parallel["pe"] == pytest.approx(single["pe"], rel=1e-5, abs=1e-5)
    np.testing.assert_allclose(
        parallel["forces"], single["forces"], rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        parallel["virials"],
        single["virials"],
        rtol=1e-4,
        atol=1e-5,
    )


@pytest.mark.parametrize("wide", [False, True], ids=["ghost-only", "wide-row"])
def test_mixed_halo_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wide: bool
) -> None:
    """Check both ranks across neighbor reuse and a fresh rebuild."""
    model = MODEL_DIR / "deeppot_dpa4c_canonical_multiblock.pt2"
    # A 4 Å cutoff and 5 Å skin put all 799 other lattice sites in a
    # central row. The isolated pair straddles the partition at x = 32 Å.
    if wide:
        lattice = np.indices((10, 10, 8)).reshape(3, -1).T + 4
        coord = np.vstack((lattice, [[31.4, 7, 7], [32.6, 7, 7]]))
    else:
        coord = np.array([[30, 7, 7], [31.4, 7, 7]])
    data = tmp_path / "mixed.lmp"
    write_lmp_data(
        [0, 64, 0, 24, 0, 24, 0, 0, 0], coord, [1] * (len(coord) - 1) + [2], data
    )
    observe_submissions(tmp_path, monkeypatch)
    run_mpi("domains", 2, data, model, "--mixed", timeout=180)
    expected = [(801, 802), (1, 2)] if wide else [(2, 2), (0, 2)]
    for rank, layout in enumerate(expected):
        initial, reused, rebuilt = submissions(rank)
        assert (initial.owned, initial.rows) == layout
        assert initial.device == rank % kokkos_devices(2)
        assert initial == reused
        assert rebuilt.generation > initial.generation
        assert replace(rebuilt, generation=initial.generation) == initial
        if wide and rank == 0:
            # The lattice alone exceeds 512 candidates per center on average.
            assert initial.edges > 800 * 512
        else:
            assert initial.edges == initial.owned


@pytest.mark.parametrize("close_at", [1, 12])
def test_halo_cutoff_crossing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close_at: int
) -> None:
    """Reuse the candidate list while one rank gains interacting pairs."""
    model = MODEL_DIR / "deeppot_dpa4c_canonical_multiblock.pt2"
    # Closing the gap from 4.25 to 3.65 Å adds 576 directed edges within
    # the 4 Å cutoff on rank zero. Only the final pair spans the rank boundary.
    sheets = [
        [x, 3 + 1.3 * y, 3 + 1.3 * z]
        for x in (5.875, 10.125)
        for y in range(8)
        for z in range(8)
    ]
    data = tmp_path / "sheets.lmp"
    write_lmp_data(
        [0, 32, 0, 16, 0, 16, 0, 0, 0],
        np.array([*sheets, [15.4, 7, 7], [16.6, 7, 7]]),
        [1] * len(sheets) + [1, 2],
        data,
    )
    observe_submissions(tmp_path, monkeypatch)
    run_mpi("domains", 2, data, model, "--close-at", str(close_at), timeout=180)
    for rank in range(2):
        initial, *reused, rebuilt = submissions(rank)
        assert initial.device == rank % kokkos_devices(2)
        assert len(reused) == close_at + 12
        assert all(call == initial for call in reused)
        assert rebuilt.generation > initial.generation
        if rank == 0:
            assert rebuilt.edges > initial.edges
        else:
            assert rebuilt.edges == initial.edges == 1


@pytest.mark.parametrize("every", [1, 2])
def test_single_block_force_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, every: int
) -> None:
    model = MODEL_DIR / "deeppot_dpa4c_canonical.pt2"
    system = read_expected_ref(model.with_suffix(".expected"))["system"]
    lx, ly, lz = np.diag(system["box"].reshape(3, 3))
    data = tmp_path / "lattice.lmp"
    write_lmp_data(
        [0, lx, 0, ly, 0, lz, 0, 0, 0],
        system["coord"].reshape(-1, 3),
        system["atype"].astype(int) + 1,
        data,
    )
    observe_submissions(tmp_path, monkeypatch)
    run_mpi(
        "domains",
        2,
        data,
        model,
        "--domain-rows",
        str(every),
        timeout=180,
    )


def test_single_block_ghost_regrowth(tmp_path: Path) -> None:
    """A returning ghost contributes the same energy and force at the same position."""
    model = MODEL_DIR / "deeppot_dpa4c_canonical.pt2"
    rcut = inspect(model).cutoff
    # The pair straddles the rank boundary at half the interaction cutoff.
    data = tmp_path / "pair.lmp"
    write_lmp_data(
        [-4 * rcut, 4 * rcut, -rcut, rcut, -rcut, rcut, 0, 0, 0],
        np.array([[-rcut / 4, 0, 0], [rcut / 4, 0, 0]]),
        [1, 2],
        data,
    )
    run_mpi(
        "domains",
        2,
        data,
        model,
        "--ghost-regrowth",
        str(2 * rcut),
        timeout=180,
    )


def test_untranslated_ghost_at_periodic_face(tmp_path: Path) -> None:
    """Identical bonds across the y partition retain identical force and virial."""
    # The first x lies inside the box, but subtracting the lower bound
    # rounds it onto the upper face. An erroneous x image then changes
    # one orientation of the bond by one float32 unit in the last place.
    # Preserve the binary64 coordinates and the orthogonal box in the file.
    a = np.nextafter(10.0, 0.0)
    b = 7.5 - 2**-23 - 3 * 2**-50
    data = tmp_path / "pairs.lmp"
    data.write_text(
        f"""Two equivalent pairs across the y partition

4 atoms
2 atom types
-30 10 xlo xhi
0 20 ylo yhi
0 20 zlo zhi

Atoms

1 1 {a} 9.9 4
2 2 {b} 10.1 4
3 1 {a - 2} 9.9 14
4 2 {b - 2} 10.1 14
"""
    )
    result = run_pair(
        data,
        MODEL_DIR / "deeppot_dpa4c_canonical_multiblock.pt2",
        processors="1 2 1",
        args=["--kokkos"],
    )
    for field in ("forces", "virials"):
        values = result[field]
        assert np.max(np.abs(values)) > 0
        np.testing.assert_array_equal(values[:2], values[2:])
