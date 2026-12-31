# SPDX-License-Identifier: LGPL-3.0-or-later
"""Kokkos domain-decomposition regressions for graph energy models.

Multi-block models exchange halo features. Single-block models can use the
same partition to return ghost forces without exchanging model features.
"""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from ....cases.deployment.expected import (
    read_expected_ref,
)
from ..launch import (
    run_mpi,
    run_pair,
)
from ..models import (
    MODEL_DIR,
    check_halo_model,
    model_metadata,
)
from ..systems import (
    write_lmp_data,
)
from .lattice import (
    write_migrating_lattice,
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
    check_halo_model(model, graph=fixture == "deeppot_dpa4_graph")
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


def test_collective_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both ranks repeat the step when only the first outgrows its edge storage."""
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
    monkeypatch.setenv("DP_PROFILER", str(tmp_path / "trace"))
    run_mpi("domains", 2, data, model, "--retry", timeout=180)
    retries = [
        line.split()[1]
        for trace in tmp_path.glob("trace.*.log")
        for line in trace.read_text().splitlines()
        if line.startswith("event=retry ")
    ]
    assert sorted(retries) == ["rank=0", "rank=1"]


@pytest.mark.parametrize("every", [1, 2])
def test_single_block_force_return(tmp_path: Path, every: int) -> None:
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
    rcut = model_metadata(model)["rcut"]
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
