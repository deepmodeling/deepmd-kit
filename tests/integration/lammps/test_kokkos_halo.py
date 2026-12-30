# SPDX-License-Identifier: LGPL-3.0-or-later
"""Kokkos domain-decomposition regressions for graph energy models.

Multi-block models exchange halo features. Single-block models can use the
same partition to return ghost forces without exchanging model features.
"""

import json
import zipfile
from pathlib import (
    Path,
)

import numpy as np
import pytest

from . import (
    constants,
)
from .models import (
    MODEL_DIR,
    read_expected_ref,
)
from .mpi import (
    run_mpi,
    run_pair,
)
from .systems import (
    write_lmp_data,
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
    with zipfile.ZipFile(model) as archive:
        metadata = json.loads(archive.read("model/extra/metadata.json"))
    explicit = fixture == "deeppot_dpa4_graph"
    assert metadata["lower_input_kind"] == ("graph" if explicit else "dpa_canonical")
    assert metadata["has_message_passing"]
    assert metadata["has_comm_artifact"] == explicit
    system = read_expected_ref(MODEL_DIR / "deeppot_dpa4_canonical.expected")["system"]
    cell = system["box"].reshape(3, 3)
    box = np.array([0, cell[0, 0], 0, cell[1, 1], 0, cell[2, 2], 0, 0, 0])
    coord = system["coord"].reshape(-1, 3).copy()
    # Atom 10 crosses the x-domain boundary before the step-2 rebuild,
    # changing the owned prefix and invalidating the previous halo plan.
    coord[9, 0] = cell[0, 0] / 2 - 0.1
    data = tmp_path / "lattice.lmp"
    types = system["atype"].astype(int) + 1
    options = []
    if virtual:
        # Interleave omitted owners and ghost images across swaps. Atom 10
        # remains real and crosses the boundary at the second step.
        types[::5] = 3
        options = ["--pair-coeff", "* * O H NULL", "--mass3", "1"]
    write_lmp_data(box, coord, types, data, migrating_atom=10)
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
        np.testing.assert_array_equal(parallel["forces"][::5], 0.0)
        np.testing.assert_array_equal(parallel["virials"][::5], 0.0)
    assert parallel["pe"] == pytest.approx(single["pe"], rel=1e-5, abs=1e-5)
    np.testing.assert_allclose(
        parallel["forces"], single["forces"], rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        parallel["virials"] / constants.nktv2p,
        single["virials"] / constants.nktv2p,
        rtol=1e-4,
        atol=1e-5,
    )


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
        "run_mpi_graph.py",
        2,
        data,
        model,
        "--kokkos",
        "--neigh-every",
        str(every),
        "--check-domain-rows",
        timeout=180,
    )


def test_single_block_ghost_regrowth(tmp_path: Path) -> None:
    """A returning ghost contributes the same energy and force at the same position."""
    model = MODEL_DIR / "deeppot_dpa4c_canonical.pt2"
    with zipfile.ZipFile(model) as archive:
        rcut = json.loads(archive.read("model/extra/metadata.json"))["rcut"]
    # The pair straddles the rank boundary at half the interaction cutoff.
    data = tmp_path / "pair.lmp"
    write_lmp_data(
        [-4 * rcut, 4 * rcut, -rcut, rcut, -rcut, rcut, 0, 0, 0],
        np.array([[-rcut / 4, 0, 0], [rcut / 4, 0, 0]]),
        [1, 2],
        data,
    )
    run_mpi(
        "run_mpi_graph.py",
        2,
        data,
        model,
        "--kokkos",
        "--boundary",
        "f f f",
        "--neigh-every",
        "1",
        "--check-ghost-regrowth",
        str(2 * rcut),
        timeout=180,
    )
