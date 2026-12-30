# SPDX-License-Identifier: LGPL-3.0-or-later
"""Magnetic forces, halo exchange and Newton accumulation in dpa4spin/kk."""

from __future__ import (
    annotations,
)

import json
import zipfile
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest

from .constants import (
    HBAR_METAL,
)
from .models import (
    MODEL_DIR,
)
from .mpi import (
    run_mpi,
)
from .systems import (
    write_lmp_data,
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
_COORD = np.array(
    [
        [5.5, 4.0, 4.0],
        [7.7, 4.4, 4.1],
        [5.8, 4.8, 4.0],
        [4.9, 4.2, 4.6],
        [8.1, 5.0, 4.3],
        [7.9, 3.7, 4.7],
    ]
)
_SPIN = np.array(
    [
        [0.0, 0.0, 0.0],
        [-0.07, 0.09, 0.03],
        [0.02, -0.06, 0.08],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
)
_TYPE = np.array([1, 1, 1, 2, 2, 2], dtype=np.int32)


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
        "run_mpi_dpa4spin.py",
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
    spin = _SPIN.copy()
    spin[0] = request.param * np.array([2.0, -1.0, 2.0]) / 3.0
    write_lmp_data(_BOX, _COORD, _TYPE, data, spin=spin)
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


def test_kokkos_matches_host_and_mpi(samples: tuple[dict, dict, dict]) -> None:
    host, single, parallel = samples
    reference = host["pair"]
    assert np.linalg.norm(_gradient(reference["snapshots"][0])) > 1e-7
    for ranks, result in ((1, single), (2, parallel)):
        sample = result["pair"]
        assert sample["pair_style"] == "dpa4spin/kk"
        assert sample["atom_style"] == "spin/kk"
        assert sample["run_style_active"] == 1
        assert sample["kokkos_active"] == sample["kokkos_ngpus"] == 1
        assert sample["newton_pair"] == 0
        assert len(sample["local_counts"]) == ranks
        assert sum(sample["local_counts"]) == 6
        assert min(sample["local_counts"]) > 0
        if ranks == 2:
            assert min(sample["ghost_counts"]) > 0
        actual = sample["snapshots"][0]
        np.testing.assert_array_equal(np.array(actual["magnetic_force"])[3:], 0.0)
        _assert_snapshot(actual, reference["snapshots"][0])
        _assert_snapshot(actual, single["pair"]["snapshots"][0])
        # Normalize BEFORE comparing so the tiny-moment case cannot pass with
        # zero force hidden by a fixed absolute tolerance.
        np.testing.assert_allclose(
            _gradient(actual),
            _gradient(reference["snapshots"][0]),
            rtol=5e-4,
            atol=5e-9,
        )
        for repeated in sample["snapshots"][1:]:
            _assert_snapshot(repeated, actual)
        virial_snapshots = sample["virial_snapshots"]
        first = virial_snapshots[0]
        _assert_snapshot(first, reference["virial_snapshots"][0])
        _assert_snapshot(first, single["pair"]["virial_snapshots"][0])
        # Requesting the per-atom virial changes no force or energy.
        _assert_snapshot(first, actual)
        _assert_snapshot(virial_snapshots[1], first)
        _assert_snapshot(sample["scaled"], first, scale=2.75)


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
    with zipfile.ZipFile(model) as archive:
        metadata = json.loads(archive.read("model/extra/metadata.json"))
    assert metadata["lower_input_kind"] == "dpa_canonical"
    assert metadata["has_message_passing"]
    assert not metadata["has_comm_artifact"]
    data = tmp_path / "nio.lmp"
    coord = _COORD.copy()
    # Atom 3 crosses x=7 before the step-2 rebuild. Its 150 Å/ps velocity
    # changes the owned-node count and the halo plan on both ranks.
    coord[2, 0] = 6.9
    write_lmp_data(_BOX, coord, _TYPE, data, spin=_SPIN, migrating_atom=3)
    single, parallel = (
        _run(tmp_path, data, model, ranks=ranks, kokkos=True, cadence=True)["pair"]
        for ranks in (1, 2)
    )
    for ranks, result in ((1, single), (2, parallel)):
        assert result["pair_style"] == "dpa4spin/kk"
        assert result["kokkos_active"] == 1
        assert len(result["local_counts"]) == ranks
        assert sum(result["local_counts"]) == 6
        assert min(result["local_counts"]) > 0
        if ranks == 2:
            assert min(result["ghost_counts"]) > 0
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
        (single, "overlay"),
        (parallel, "overlay"),
        (parallel, "overlay_newton"),
    ):
        overlay = result[name]
        assert overlay["pair_style"] == "hybrid/overlay/kk"
        assert overlay["newton_pair"] == int(name == "overlay_newton")
        assert overlay["run_style_active"] == 1
        for key in ("snapshots", "virial_snapshots"):
            for snapshot in overlay[key]:
                _assert_snapshot(snapshot, host["pair"][key][0], scale=2.0)
                _assert_snapshot(snapshot, result["pair"][key][0], scale=2.0)
