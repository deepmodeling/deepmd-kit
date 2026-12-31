# SPDX-License-Identifier: LGPL-3.0-or-later
"""Virtual-spin domain exchange, list reuse and changing moment lengths."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest

from ....cases.data import (
    water,
)
from .. import (
    constants,
)
from ..launch import (
    run_pair,
)
from ..models import (
    MODEL_DIR,
)
from ..systems import (
    NIO_COORD,
    NIO_SPIN,
    NIO_TYPES,
    write_lmp_data,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

pytestmark = pytest.mark.mpi

SINGLE = MODEL_DIR / "deeppot_dpa3_spin.pt2"
EXCHANGE = MODEL_DIR / "deeppot_dpa3_spin_mpi.pt2"


@pytest.fixture(scope="module")
def data_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("virtual-spin") / "nio.lmp"
    write_lmp_data(water.BOX, NIO_COORD, NIO_TYPES, path, spin=NIO_SPIN)
    return path


def _evaluate(
    data: Path,
    ranks: int,
    *,
    model: Path = EXCHANGE,
    args: list[str] | None = None,
    diagnostic: str | None = None,
) -> dict:
    return run_pair(
        data,
        model,
        nprocs=ranks,
        runner="virtual_spin",
        args=args,
        diagnostic=diagnostic,
    )


def _check_spin_outputs(actual: dict, reference: dict) -> None:
    assert actual["pe"] == pytest.approx(reference["pe"], rel=1e-10, abs=1e-12)
    for name in ("forces", "force_mag"):
        np.testing.assert_allclose(actual[name], reference[name], atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        actual["virials"], reference["virials"], atol=1e-8 / constants.nktv2p, rtol=0
    )


@pytest.fixture(scope="module")
def reference(data_file: Path) -> dict:
    result = _evaluate(data_file, 1)
    assert np.isfinite(result["pe"])
    assert np.max(np.abs(result["force_mag"][:2])) > 1e-8
    np.testing.assert_array_equal(result["force_mag"][2:], 0.0)
    return result


@pytest.mark.parametrize("no_map", [False, True], ids=["mapped", "no-map"])
def test_feature_exchange(data_file: Path, reference: dict, no_map: bool) -> None:
    """MPI uses the halo plan even without a map from ghost ID to owner."""
    actual = _evaluate(data_file, 2, args=["--no-atom-map"] if no_map else [])
    _check_spin_outputs(actual, reference)


@pytest.mark.parametrize("newton", [True, False])
def test_rotate_spin_on_cached_step(tmp_path: Path, newton: bool) -> None:
    """A rotated virtual site crosses the cutoff before a neighbor rebuild."""
    # The second Ni image lies 4.75 A beyond the domain face. Reversing
    # its spin brings its virtual site within 4 A of the first Ni while
    # the physical pair remains 4.8 A apart. The reference includes both
    # atoms even with the unextended cutoff and its 2 A skin.
    initial, final = tmp_path / "initial.lmp", tmp_path / "final.lmp"
    cell = np.array([0, 24, 0, 18, 0, 18, 0, 0, 0])
    positions = np.array(
        [[0.05, 9, 9], [19.25, 9, 9], [1.11, 9.2, 9.1], [18.29, 9.1, 9.4]]
    )
    moments = np.zeros_like(NIO_SPIN)
    moments[:2, 0] = [-1.2, -4.2]
    write_lmp_data(cell, positions, NIO_TYPES, initial, spin=moments)
    moments[1, 0] = 4.2
    write_lmp_data(cell, positions, NIO_TYPES, final, spin=moments)
    args = ["--skin", "0.05", "--set-spin", "atom 2 spin/atom 4.2 1 0 0"]
    if not newton:
        args.append("--newton-off")
    out_mpi = _evaluate(initial, 2, args=args)
    out_ref = _evaluate(final, 1)
    assert np.max(np.abs(out_ref["force_mag"][:2])) > 1e-8
    np.testing.assert_array_equal(out_ref["force_mag"][2:], 0.0)
    _check_spin_outputs(out_mpi, out_ref)


def test_moment_outgrows_list(data_file: Path) -> None:
    """A single owner exceeding the displacement bound invalidates every rank."""
    _evaluate(
        data_file,
        2,
        args=["--set-spin", "atom 2 spin/atom 4.2 1 0 0"],
        diagnostic="run ... pre yes",
    )


@pytest.mark.parametrize("partition", ["ghosts", "excluded", "empty"])
def test_pair_deepmd_mpi_dpa3_spin_empty_subdomain(
    tmp_path: Path, partition: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank without active centers participates in both halo exchanges."""
    data = tmp_path / "partition.lmp"
    cell = water.BOX.copy()
    cell[1] = 64 if partition == "empty" else 30
    positions, moments, types = NIO_COORD, NIO_SPIN, NIO_TYPES
    args = []
    if partition == "empty":
        # The communication cutoff reaches neither face of the first slab.
        positions = NIO_COORD + np.array([8.0, 0.0, 0.0])
    elif partition == "excluded":
        # A rank owning one NULL atom still forwards real ghosts.
        positions = np.vstack((NIO_COORD, [16.0, 6.0, 6.0]))
        moments = np.vstack((NIO_SPIN, np.zeros(3)))
        types = np.append(NIO_TYPES, 3)
        args = ["--pair-coeff", "* * Ni O NULL", "--mass3", "1.0"]
    write_lmp_data(cell, positions, types, data, spin=moments)
    out_ref = _evaluate(data, 1, args=args)
    # The MPI program requires nonempty inputs even on a rank with no atoms.
    monkeypatch.setenv("AOTI_RUNTIME_CHECK_INPUTS", "1")
    out_mpi = _evaluate(data, 2, args=[*args, "--partition", partition])

    _check_spin_outputs(out_mpi, out_ref)


def test_interleaved_null_ghosts(tmp_path: Path) -> None:
    """NULL atoms on both sides of the split enter the physical send lists."""
    data = tmp_path / "null.lmp"
    positions = np.vstack([NIO_COORD, [5.5, 6.0, 6.0], [7.5, 7.0, 7.0]])
    write_lmp_data(
        water.BOX,
        positions,
        np.append(NIO_TYPES, [3, 3]),
        data,
        spin=np.vstack([NIO_SPIN, np.zeros((2, 3))]),
    )
    args = ["--pair-coeff", "* * Ni O NULL", "--mass3", "1.0"]
    multi = _evaluate(data, 2, args=args)
    _check_spin_outputs(multi, _evaluate(data, 1, args=args))
    np.testing.assert_array_equal(multi["forces"][4:], 0.0)
    np.testing.assert_array_equal(multi["force_mag"][4:], 0.0)


def test_owner_map_without_exchange(data_file: Path, reference: dict) -> None:
    output = _evaluate(data_file, 1, model=SINGLE)
    for name in ("pe", "forces", "force_mag"):
        assert np.isfinite(output[name]).all()
    _check_spin_outputs(output, reference)


@pytest.mark.parametrize("model", [SINGLE, EXCHANGE])
def test_single_rank_requires_atom_map(data_file: Path, model: Path) -> None:
    _evaluate(
        data_file,
        1,
        model=model,
        args=["--no-atom-map"],
        diagnostic="atom_modify map yes",
    )


def test_multiple_ranks_require_exchange(data_file: Path) -> None:
    _evaluate(
        data_file,
        2,
        model=SINGLE,
        diagnostic="This model has no multi-rank communication program.",
    )
