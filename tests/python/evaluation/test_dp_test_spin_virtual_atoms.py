# SPDX-License-Identifier: LGPL-3.0-or-later
"""Effective frame and atom selections for real and magnetic forces."""

from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import numpy as np
import pytest

from deepmd.evaluation.dataset import (
    ChunkContext,
)
from deepmd.evaluation.energy import (
    EnergyTester,
)
from deepmd.evaluation.metrics import (
    SPIN_FULL_VALIDATION_PROFILE,
)
from deepmd.evaluation.reduction import (
    merge_weighted_errors,
)

from .predictions import (
    predict_columns,
)


def test_spin_force_selection(tmp_path: Path) -> None:
    """Independent missing labels, padding and spin masks survive uneven chunks."""
    types = np.array([[0, -1, 1], [1, 0, 2], [0, 1, -1], [-1, -1, -1]])
    nframes = len(types)
    valid = types >= 0
    # The model includes padding in its magnetic mask. Physical and magnetic
    # validity must both hold before a component enters an error sum.
    magnetic = types != 1
    force = np.arange(types.size * 3, dtype=float).reshape(*types.shape, 3) / 10 + 1
    force[..., 1] *= -1
    predictions = {
        "energy": np.zeros((nframes, 1)),
        "virial": np.zeros((nframes, 9)),
        "force": np.where(valid[..., None], force, np.nan),
        "force_mag": force * 2,
        "mask_mag": magnetic,
    }
    labels = {
        "type": types,
        "coord": np.zeros_like(force),
        "spin": np.zeros_like(force),
        "energy": np.zeros((nframes, 1)),
        "virial": np.zeros((nframes, 9)),
        "force": np.zeros_like(force),
        "force_mag": np.where(valid[..., None], np.full_like(force, 0.25), np.nan),
        "find_force": np.array([True, False, True, True]),
        "find_force_mag": np.array([False, True, True, True]),
    }

    def evaluate(rows: slice, expected: set[str], detail: Path | None = None) -> dict:
        batch = {key: value[rows] for key, value in labels.items()}
        outputs = {key: value[rows] for key, value in predictions.items()}

        tester = EnergyTester(
            predict=predict_columns(outputs, expected),
            has_spin=True,
            available_outputs=frozenset(outputs),
        )
        sums = tester.evaluate_chunk(
            SimpleNamespace(pbc=False, mixed_type=True),
            batch,
            ChunkContext("spin", detail),
        )
        validation = SPIN_FULL_VALIDATION_PROFILE.compute_system_metrics(
            outputs, batch, has_pbc=False
        )
        assert validation == sums
        return sums

    full = evaluate(slice(None), set(predictions), tmp_path / "spin")
    both = {"force", "force_mag", "mask_mag"}
    split = [
        evaluate(slice(1), {"force"}),
        evaluate(slice(1, 3), both),
        evaluate(slice(3, 4), both),
    ]
    assert split[0].keys() == {"mae_fr", "rmse_fr"}
    assert split[-1] == {}
    for actual in (merge_weighted_errors([full]), merge_weighted_errors(split)):
        assert actual.keys() == {"mae_fr", "rmse_fr", "mae_fm", "rmse_fm"}
        for suffix, key, mask in (
            ("fr", "force", valid),
            ("fm", "force_mag", valid & magnetic),
        ):
            selected = mask & labels[f"find_{key}"][:, None]
            values = predictions[key][selected] - labels[key][selected]
            assert actual[f"mae_{suffix}"] == pytest.approx(
                (np.abs(values).mean(), values.size)
            )
            assert actual[f"rmse_{suffix}"] == pytest.approx(
                (np.sqrt(np.mean(values**2)), values.size)
            )

    for suffix, key, mask in (
        ("fr", "force", np.ones_like(valid)),
        ("fm", "force_mag", magnetic),
    ):
        rows = np.loadtxt(tmp_path / f"spin.{suffix}.out")
        reference = np.where(labels[f"find_{key}"][:, None, None], labels[key], np.nan)
        np.testing.assert_equal(rows[:, :3], reference[mask])
        np.testing.assert_equal(rows[:, 3:], predictions[key][mask])
    assert np.all(labels["force"] == 0)


def test_spin_fixed_types_without_magnetic_sites() -> None:
    """Identical type rows omit magnetic errors on excluded sites."""
    result = SPIN_FULL_VALIDATION_PROFILE.compute_system_metrics(
        {
            "force": np.ones((2, 2, 3)),
            "force_mag": np.ones((2, 2, 3)),
            "mask_mag": np.array([[False, True], [False, True]]),
        },
        {
            "type": np.array([[1, -1], [1, -1]]),
            "force": np.zeros((2, 2, 3)),
            "force_mag": np.zeros((2, 2, 3)),
            "find_force": True,
            "find_force_mag": True,
        },
        has_pbc=False,
    )
    assert merge_weighted_errors([result]) == {"mae_fr": (1, 6), "rmse_fr": (1, 6)}


def test_spin_missing_magnetic_arrays_still_raises() -> None:
    """A requested magnetic metric needs both arrays and the model mask."""
    with pytest.raises(RuntimeError, match="magnetic force arrays and mask"):
        SPIN_FULL_VALIDATION_PROFILE.compute_system_metrics(
            {"force": np.zeros((1, 6))},
            {"type": np.array([[0, -1]]), "find_force_mag": 1.0},
            has_pbc=False,
        )
