# SPDX-License-Identifier: LGPL-3.0-or-later
"""Canonical ensemble deviations across migration, repeated runs and step resets.

The compressed model drives the dynamics. An independent prediction with
each model defines the reference deviation, including on empty domains.
"""

from __future__ import (
    annotations,
)

import json
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest

from tests.integration.lammps.fixtures.launch import (
    run_mpi,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)
from tests.integration.lammps.fixtures.pair import (
    deviation_row,
)
from tests.integration.lammps.fixtures.systems import (
    write_migrating_lattice,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

pytestmark = pytest.mark.mpi

# Both models of a kind are conditioned on a charge/spin state, and each
# evaluates its default.
_MODELS = {
    "energy": ("deeppot_dpa4c_canonical", "deeppot_dpa4_canonical"),
    "spin": ("deeppot_dpa4c_canonical_spin", "deeppot_dpa4_canonical_spin"),
}
_STYLES = {
    "deepmd": "energy",
    "deepmd/kk": "energy",
    "dpa4spin": "spin",
    "dpa4spin/kk": "spin",
}
_STYLE_CASES = [
    pytest.param(style, marks=pytest.mark.kokkos) if style.endswith("/kk") else style
    for style in _STYLES
]


def _run(
    style: str, ranks: int, tmp_path: Path, vacuum: float = 0.0, point: bool = False
) -> dict:
    kind = _STYLES[style]
    models = [MODEL_DIR / f"{name}.pt2" for name in _MODELS[kind]]
    for model in models:
        assert model.is_file(), f"Generate the canonical fixture first: {model}"
    data = tmp_path / "lattice.lmp"
    write_migrating_lattice(data, models[1].with_suffix(".expected"), vacuum=vacuum)
    output = tmp_path / "result.json"
    run_mpi(
        "lattice_deviation",
        ranks,
        data,
        output,
        "--style",
        style,
        "--models",
        *models,
        *(["--point"] if point else []),
        timeout=900,
    )
    return json.loads(output.read_text())


def _reference_row(single: list[dict], style: str) -> np.ndarray:
    """Compute the expected deviations from the two isolated models."""
    magnetic = None
    if _STYLES[style] == "spin":
        assert single[0]["magnetic_sites"] == single[1]["magnetic_sites"]
        magnetic = np.array([model["magnetic_force"] for model in single])
        magnetic = magnetic[:, single[0]["magnetic_sites"]]
    return deviation_row(
        np.array([model["force"] for model in single]),
        np.array([model["virial"] for model in single]),
        magnetic=magnetic,
    )


def _check_single_point(result: dict, style: str) -> None:
    """Only the first member drives the simulation, while both contribute to deviation."""
    single = result["single"]
    expected = _reference_row(single, style)
    assert np.max(expected[1:4]) > 1e-3, "the fixtures must disagree"
    ensemble = result["ensemble"]
    if _STYLES[style] == "spin":
        magnetic = np.array([model["magnetic_force"] for model in single])
        assert np.max(np.abs(magnetic[1] - magnetic[0])) > 1e-6
        np.testing.assert_allclose(
            ensemble["magnetic_force"], magnetic[0], rtol=1e-5, atol=1e-6
        )
    assert ensemble["energy"] == pytest.approx(single[0]["energy"], rel=1e-5, abs=1e-6)
    np.testing.assert_allclose(
        ensemble["virial"], single[0]["virial"][:6], rtol=1e-4, atol=1e-5
    )
    rows = np.array(ensemble["rows"])
    assert rows.shape == (1, 1 + len(expected))
    assert rows[0, 0] == 0
    # The canonical kernels run in float32 and the per-atom virial of the
    # single models sums along another path than the virial of the ensemble.
    np.testing.assert_allclose(rows[0, 1:], expected, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(
        ensemble["force"], single[0]["force"], rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("style", _STYLE_CASES)
def test_model_deviation(style: str, ranks: int, tmp_path: Path) -> None:
    result = _run(style, ranks, tmp_path)
    _check_single_point(result, style)

    # Both a second run and a timestep reset repeat earlier step numbers.
    steps = np.array([*range(7), 6, 7, 1, 2])
    even = steps % 2 == 0
    every_step = np.array(result["every_step"]["rows"])
    every_second = np.array(result["every_second_step"]["rows"])
    np.testing.assert_array_equal(every_step[:, 0], steps)
    np.testing.assert_array_equal(every_second[:, 0], steps[even])
    np.testing.assert_allclose(
        every_second[:, 1:], every_step[even, 1:], rtol=1e-4, atol=1e-6
    )
    counts = result["every_step"]["local_counts"]
    assert all(min(step) > 0 for step in counts)
    if ranks == 2:
        # One atom migrates during the six-step run.
        assert counts[1] == [counts[0][0] - 1, counts[0][1] + 1]
        expected = _reference_row(result["every_step"]["after_reset"], style)
        assert not np.allclose(expected, every_step[2, 1:], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(every_step[-1, 1:], expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("style", _STYLE_CASES)
def test_model_deviation_with_an_empty_rank(style: str, tmp_path: Path) -> None:
    """A rank without local or ghost atoms takes part in the deviation."""
    # Four ranks along x over the lattice and 27 Angstrom of vacuum: the third
    # rank lies farther than the cutoff and the skin from every atom.
    result = _run(style, 4, tmp_path, vacuum=27.0, point=True)
    assert min(result["ensemble"]["atom_counts"]) == 0
    _check_single_point(result, style)
