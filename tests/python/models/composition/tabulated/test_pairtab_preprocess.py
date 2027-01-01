# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read uniformly spaced pair potentials and extend their cutoff on the same grid."""

import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.dpmodel.composition.terms.pairtab import (
    PairTab,
)
from tests.python.models.composition.linear.terms import (
    TABLE,
)


def test_nonzero_endpoint(tmp_path: Path) -> None:
    """A cutoff inside the next grid interval still needs a zero endpoint."""
    path = tmp_path / "pairs.txt"
    np.savetxt(path, TABLE)
    np.testing.assert_array_equal(PairTab(str(path), 0.020).vdata, TABLE)
    padded = np.vstack([TABLE, [0.025, 0.0, 0.0, 0.0]])
    for cutoff in (0.022, 0.028, 0.030):
        np.testing.assert_allclose(PairTab(str(path), cutoff).vdata, padded, atol=1e-14)
    extended = PairTab(str(path), 0.032)
    # For the cubic joining each last value to zero, the halfway basis
    # coefficients of the value and endpoint slope are 1/2 and 1/8.
    tail = [[0.025, 0.1246875, 0.19925, 0.3740625], [0.030, 0.0, 0.0, 0.0]]
    np.testing.assert_allclose(extended.vdata, np.vstack([TABLE, tail]), atol=1e-14)
    record = extended.serialize()
    np.testing.assert_equal(PairTab.deserialize(record).serialize(), record)


def test_flat_endpoint_reaches_zero_on_the_same_grid_step(tmp_path: Path) -> None:
    """A two-step extension reaches zero at the first added knot in any units."""
    for step in (1.0, 0.1, 0.03):
        radii = np.arange(6) * step
        path = tmp_path / f"pairs-{step}.txt"
        np.savetxt(path, np.column_stack((radii, [3, 1, 1, 1, 1, 1])))
        table = PairTab(str(path), 7 * step)
        np.testing.assert_allclose(table.vdata[-1], [6 * step, 0.0], atol=1e-14)


def test_decayed_and_mixed_endpoints(tmp_path: Path) -> None:
    """Fully decayed tables extend with zeros, while a live pair needs a spline."""
    decayed = np.vstack([TABLE[1:], [0.025, 0.0, 0.0, 0.0]])
    path = tmp_path / "decayed.txt"
    np.savetxt(path, decayed)
    original = PairTab(str(path))
    coefficients = PairTab.coefficient_grid(*original.get())
    for cutoff, extra_rows in ((0.023, 0), (0.025, 0), (0.028, 1), (0.033, 2)):
        expected = np.pad(decayed, ((0, extra_rows), (0, 0)))
        expected[len(decayed) :, 0] = [0.030, 0.035][:extra_rows]
        extended = PairTab(str(path), cutoff)
        np.testing.assert_allclose(extended.vdata, expected)
        grid = PairTab.coefficient_grid(*extended.get())
        np.testing.assert_array_equal(grid[:, :, : original.nspline], coefficients)
        np.testing.assert_array_equal(grid[:, :, original.nspline :], 0.0)

    mixed = np.vstack([TABLE, [0.025, 0.0, 0.1, 0.0]])
    path = tmp_path / "mixed.txt"
    np.savetxt(path, mixed)
    np.testing.assert_array_equal(PairTab(str(path), 0.025).vdata, mixed)
    padded = np.vstack([mixed, [0.030, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(PairTab(str(path), 0.028).vdata, padded, atol=1e-14)
    # The nonzero endpoint extends every pair with the same cubic basis.
    midpoint = [0.030, -0.0003125, 0.049625, -0.0009375]
    expected = np.vstack([mixed, midpoint, [0.035, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(PairTab(str(path), 0.037).vdata, expected, atol=1e-14)


def test_invalid_grid_keeps_loaded_table(tmp_path: Path) -> None:
    """Reject non-monotone and uneven grids, including very small spacings."""
    path = tmp_path / "pairs.txt"
    np.savetxt(path, TABLE)
    table = PairTab(str(path))
    original = copy.deepcopy(table.serialize())
    for radii, message in (
        ([0.0, 0.01, 0.02, 0.09, 0.16], "evenly spaced"),
        ([0.0, 1e-10, 1.1e-9, 2.1e-9, 3.1e-9], "evenly spaced"),
        ([0.01, 0.01, 0.02], "strictly increasing"),
        ([0.04, 0.03, 0.02], "strictly increasing"),
    ):
        invalid = tmp_path / "invalid.txt"
        np.savetxt(invalid, np.column_stack((radii, np.exp(-np.array(radii)))))
        with pytest.raises(ValueError, match=message):
            table.reinit(str(invalid))
        np.testing.assert_equal(table.serialize(), original)

    np.savetxt(invalid, [[0.0, 1.0], [0.5, np.nan], [1.0, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        table.reinit(str(invalid))
    np.testing.assert_equal(table.serialize(), original)


def test_grid_spacing_uses_the_whole_interval(tmp_path: Path) -> None:
    """The endpoint spacing survives a rounded text grid and a noisy first step."""
    noisy = np.linspace(0.0, 1.0, 1001)
    noisy[1] += 9.9e-6
    for index, (radii, fmt, step) in enumerate(
        (
            (np.linspace(0, 4e-9, 5), "%.16e", 1e-9),
            (noisy, "%.16e", 1e-3),
            (np.linspace(0, 6.0, 1000), "%.6f", 6 / 999),
        )
    ):
        path = tmp_path / f"table_{index}.txt"
        np.savetxt(path, np.column_stack((radii, np.exp(-radii))), fmt=fmt)
        np.testing.assert_allclose(PairTab(str(path)).hh, step, rtol=1e-6)
