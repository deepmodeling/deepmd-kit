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

from .models import (
    MODEL_DIR,
    read_expected_ref,
)
from .mpi import (
    run_mpi,
)
from .pair import (
    deviation_row,
)
from .systems import (
    write_lmp_data,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

pytestmark = [pytest.mark.mpi, pytest.mark.kokkos]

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


def _write_data(kind: str, path: Path, vacuum: float = 0.0) -> None:
    """Write the lattice of the fixtures with one atom about to change rank.

    ``vacuum`` widens the box along x beyond the lattice, in Angstrom.
    """
    system = read_expected_ref(MODEL_DIR / f"{_MODELS[kind][1]}.expected")["system"]
    cell = system["box"].reshape(3, 3)
    box = np.array([0, cell[0, 0] + vacuum, 0, cell[1, 1], 0, cell[2, 2], 0, 0, 0])
    coord = system["coord"].reshape(-1, 3).copy()
    types = system["atype"].astype(int) + 1
    # Atom 10 crosses the x-domain boundary at step 2, before the rebuild of
    # step 3, so the ranks exchange it while no deviation is due.
    coord[9, 0] = cell[0, 0] / 2 - 0.1
    spin = system["spin"].reshape(-1, 3) if kind == "spin" else None
    write_lmp_data(box, coord, types, path, spin=spin, migrating_atom=10)


def _run(
    style: str, ranks: int, tmp_path: Path, vacuum: float = 0.0, point: bool = False
) -> dict:
    kind = _STYLES[style]
    models = [MODEL_DIR / f"{name}.pt2" for name in _MODELS[kind]]
    for model in models:
        assert model.is_file(), f"Generate the canonical fixture first: {model}"
    data = tmp_path / "lattice.lmp"
    _write_data(kind, data, vacuum)
    output = tmp_path / "result.json"
    run_mpi(
        "run_mpi_model_devi_canonical.py",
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


def _check_single_point(result: dict, style: str) -> None:
    """The deviation of the ensemble matches that of the models alone."""
    single = result["single"]
    magnetic = None
    if _STYLES[style] == "spin":
        magnetic = np.array([model["magnetic_force"] for model in single])
    expected = deviation_row(
        np.array([model["force"] for model in single]),
        np.array([model["virial"] for model in single]),
        magnetic=magnetic,
    )
    assert np.max(expected[3:6]) > 1e-3, "the fixtures must disagree"
    ensemble = result["ensemble"]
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
@pytest.mark.parametrize("style", list(_STYLES))
def test_model_deviation(style: str, ranks: int, tmp_path: Path) -> None:
    result = _run(style, ranks, tmp_path)
    _check_single_point(result, style)

    # The steps of the six-step run, of the one-step run that follows, and of
    # the one-step run after the reset of the step to one; every second step
    # writes the rows of the even steps.
    every_step = np.array(result["every_step"]["rows"])
    every_second = np.array(result["every_second_step"]["rows"])
    np.testing.assert_array_equal(every_step[:, 0], [*range(7), 6, 7, 1, 2])
    np.testing.assert_array_equal(every_second[:, 0], [0, 2, 4, 6, 6, 2])
    np.testing.assert_allclose(
        every_second, every_step[[0, 2, 4, 6, 7, 10]], rtol=1e-4, atol=1e-6
    )
    counts = result["every_step"]["local_counts"]
    assert all(min(step) > 0 for step in counts)
    if ranks == 2:
        # Atom 10 changed rank at the rebuild of step 3.
        assert counts[1] == [counts[0][0] - 1, counts[0][1] + 1]


@pytest.mark.parametrize("style", list(_STYLES))
def test_model_deviation_with_an_empty_rank(style: str, tmp_path: Path) -> None:
    """A rank without local or ghost atoms takes part in the deviation."""
    # Four ranks along x over the lattice and 27 Angstrom of vacuum: the third
    # rank lies farther than the cutoff and the skin from every atom.
    result = _run(style, 4, tmp_path, vacuum=27.0, point=True)
    assert min(result["ensemble"]["atom_counts"]) == 0
    _check_single_point(result, style)
