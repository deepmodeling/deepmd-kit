# SPDX-License-Identifier: LGPL-3.0-or-later
"""Magnetic forces, halo exchange and Newton accumulation in dpa4spin/kk."""

from __future__ import (
    annotations,
)

import json
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest

from ....cases.data import (
    nio,
)
from ..constants import (
    HBAR_METAL,
)
from ..launch import (
    run_mpi,
)
from ..models import (
    MODEL_DIR,
    check_halo_model,
)
from ..systems import (
    write_magnetic_data,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

pytestmark = [pytest.mark.kokkos, pytest.mark.mpi]
_MODEL = MODEL_DIR / "deeppot_dpa4c_spin_lmp_kokkos.pt2"
_BOX = np.array([0.0, 14.0, 0.0, 14.0, 0.0, 14.0, 0.0, 0.0, 0.0])
# Both ranks own atoms and interact across the x=7 domain boundary. The box
# exceeds twice the cutoff, as required by the single-rank folded /kk graph.
_COORD = nio.COORDS[0] + np.array([4.5, 3.0, 3.0])


def _run(
    tmp_path: Path,
    data: Path,
    model: Path,
    *,
    ranks: int,
    kokkos: bool,
    cadence: bool = False,
) -> dict:
    output = tmp_path / f"{'kokkos' if kokkos else 'host'}-{ranks}.json"
    run_mpi(
        "dpa4spin",
        ranks,
        data,
        model,
        output,
        "--ranks",
        str(ranks),
        *(["--kokkos"] if kokkos else []),
        *(["--cadence"] if cadence else []),
    )
    return json.loads(output.read_text())


@pytest.fixture(scope="module", params=[0.0, 1e-8, 0.2], ids=["zero", "tiny", "finite"])
def samples(
    tmp_path_factory: pytest.TempPathFactory,
    request: pytest.FixtureRequest,
) -> tuple[dict, dict, dict]:
    directory = tmp_path_factory.mktemp(f"dpa4spin-kk-{request.param}")
    data = directory / "nio.lmp"
    write_magnetic_data(data, _BOX, _COORD, magnitude=request.param)
    return (
        _run(directory, data, _MODEL, ranks=1, kokkos=False),
        _run(directory, data, _MODEL, ranks=1, kokkos=True),
        _run(directory, data, _MODEL, ranks=2, kokkos=True),
    )


def _assert_snapshot(actual: dict, expected: dict, scale: float = 1.0) -> None:
    """Compare outputs at the same timestep using the canonical fp32 tolerances."""
    assert actual["step"] == expected["step"]
    assert actual["ids"] == expected["ids"] == list(range(1, 7))
    np.testing.assert_allclose(actual["spin"], expected["spin"], atol=0, rtol=0)
    # The canonical kernels use float32; edge/reduction ordering differs between
    # host, folded single-rank and extended multi-rank graphs. A snapshot holds
    # the per-atom virial only when its run requested it; the global virial
    # sums six atoms.
    fields = [("force", 2e-7), ("magnetic_force", 5e-9), ("global_virial", 1e-6)]
    if "virial" in expected:
        fields.append(("virial", 2e-7))
    for name, atol in fields:
        np.testing.assert_allclose(
            actual[name],
            scale * np.array(expected[name]),
            rtol=5e-4,
            atol=atol,
            err_msg=f"{name} at step {expected['step']}",
        )
    # A fixed absolute tolerance on precession alone can hide a missing
    # derivative on a site with a very small magnetic moment.
    np.testing.assert_allclose(
        _gradient(actual), scale * _gradient(expected), rtol=5e-4, atol=5e-9
    )
    if "virial" in actual:
        # The pair fills the global and the per-atom virial from separate
        # outputs of the model, whose totals agree. The first six centroid
        # components (xx, yy, zz, xy, xz, yz) are the global ones.
        np.testing.assert_allclose(
            np.sum(actual["virial"], axis=0)[:6],
            actual["global_virial"],
            rtol=5e-4,
            atol=1e-6,
        )
    assert actual["energy"] == pytest.approx(
        scale * expected["energy"], rel=5e-6, abs=2e-7
    )


def _gradient(snapshot: dict) -> np.ndarray:
    """Recover -dE/dS from the precession magnetic force of the moving moments."""
    moments = np.array(snapshot["spin"])[:, 3]
    finite = moments > 0
    precession = np.array(snapshot["magnetic_force"])
    # A zero moment stores exactly zero.
    np.testing.assert_array_equal(precession[~finite], 0.0)
    return precession[finite] * (HBAR_METAL / moments[finite, None])


def _check_domains(sample: dict, ranks: int) -> None:
    local = sample["local_counts"]
    assert len(local) == ranks
    assert sum(local) == len(_COORD)
    assert min(local) > 0
    if ranks == 2:
        assert min(sample["ghost_counts"]) > 0


def test_kokkos_matches_host_and_mpi(samples: tuple[dict, dict, dict]) -> None:
    host, single, parallel = samples
    reference = host["pair"]
    initial = reference["snapshots"][0]
    if initial["spin"][0][3] > 0:
        assert np.linalg.norm(_gradient(initial)[0]) > 1e-7
    for ranks, result in ((1, single), (2, parallel)):
        sample = result["pair"]
        _check_domains(sample, ranks)
        assert sample["newton_pair"] == 0
        actual = sample["snapshots"][0]
        np.testing.assert_array_equal(np.array(actual["magnetic_force"])[3:], 0.0)
        _assert_snapshot(actual, reference["snapshots"][0])
        for repeated in sample["snapshots"][1:]:
            _assert_snapshot(repeated, actual)
        virial_snapshots = sample["virial_snapshots"]
        first = virial_snapshots[0]
        _assert_snapshot(first, reference["virial_snapshots"][0])
        # Requesting the per-atom virial changes no force or energy.
        _assert_snapshot(first, actual)
        _assert_snapshot(virial_snapshots[1], first)
        _assert_snapshot(sample["scaled"], first, scale=2.75)
    for key in ("snapshots", "virial_snapshots"):
        _assert_snapshot(parallel["pair"][key][0], single["pair"][key][0])


@pytest.mark.parametrize(
    "fixture",
    ["deeppot_dpa4c_canonical_spin_multiblock", "deeppot_dpa4_canonical_spin"],
)
def test_multiblock_halo_survives_neighbor_rebuild(
    tmp_path: Path,
    fixture: str,
) -> None:
    """Two ranks exchange active block features on rebuilt and reused lists.

    The fused operators of a compressed DPA4C evaluate one fixture and the
    graph forward of a DPA4 the other.
    """
    model = _MODEL.with_name(f"{fixture}.pt2")
    assert model.is_file(), f"Generate the multiblock canonical fixture: {model}"
    check_halo_model(model)
    data = tmp_path / "nio.lmp"
    coord = _COORD.copy()
    # Atom 3 crosses x=7 before the step-2 rebuild. Its 150 Å/ps velocity
    # changes the owned-node count and the halo plan on both ranks.
    coord[2, 0] = 6.9
    write_magnetic_data(data, _BOX, coord, migrating_atom=3)
    single, parallel = (
        _run(tmp_path, data, model, ranks=ranks, kokkos=True, cadence=True)["pair"]
        for ranks in (1, 2)
    )
    for ranks, result in ((1, single), (2, parallel)):
        _check_domains(result, ranks)
        assert result["neighbor_ages"] == [0, 1, 0, 1]
        counts = result["local_count_history"]
        assert counts[0] == counts[1] and counts[2] == counts[3]
        if ranks == 2:
            assert counts[2] == [counts[0][0] - 1, counts[0][1] + 1]
    for actual, expected in zip(
        parallel["snapshots"], single["snapshots"], strict=True
    ):
        assert np.linalg.norm(expected["magnetic_force"]) > 1e-7
        _assert_snapshot(actual, expected)


def test_kokkos_overlay_accumulates(samples: tuple[dict, dict, dict]) -> None:
    host, single, parallel = samples
    # The centroid tally leaves ghost forces for reverse communication.
    # Both substyles must contribute exactly once to each force field.
    for result, name in (
        (host, "overlay"),
        (single, "overlay"),
        (parallel, "overlay"),
        (parallel, "overlay_newton"),
    ):
        overlay = result[name]
        if result is not host:
            assert overlay["newton_pair"] == int(name == "overlay_newton")
        for key in ("snapshots", "virial_snapshots"):
            for snapshot in overlay[key]:
                _assert_snapshot(snapshot, host["pair"][key][0], scale=2.0)
                if result is not host:
                    _assert_snapshot(snapshot, result["pair"][key][0], scale=2.0)
