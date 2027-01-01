# SPDX-License-Identifier: LGPL-3.0-or-later
"""Error totals for complete validation passes."""

import numpy as np
import pytest

from deepmd.config.arguments.validation import (
    ENERGY_FULL_VALIDATION_PROFILE,
    SPIN_FULL_VALIDATION_PROFILE,
)
from deepmd.metrics.reduction import (
    merge_weighted_errors,
)
from deepmd.train.reporting.validation import (
    compute_system_metrics,
)


def test_residual_precedes_normalization() -> None:
    """Dividing adjacent energy values separately can erase their difference."""
    energy = np.array([1.2, np.nan, 0.0])
    reference = np.array([np.nextafter(energy[0], np.inf), np.nan, 0.0])
    totals = compute_system_metrics(
        ENERGY_FULL_VALIDATION_PROFILE,
        {"energy": energy, "energy_counts": np.array([3, 0, 1])},
        {
            "type": np.zeros((3, 4), dtype=int),
            "find_energy": True,
            "energy": reference,
        },
        False,
    )
    expected = (reference[0] - energy[0]) / 3
    assert totals["mae_e_per_atom"].total == expected
    assert totals["mae_e_per_atom"].weight == 2


def test_symmetric_metrics_use_nine_components() -> None:
    prediction = {"energy": np.zeros((1, 1)), "virial": np.eye(3).reshape(1, 9)}
    labels = {
        "type": np.zeros((1, 2), dtype=np.int32),
        "find_virial": 1.0,
        "virial": np.zeros((1, 9)),
        "box": (2 * np.eye(3)).reshape(1, 9),
    }
    for profile in (ENERGY_FULL_VALIDATION_PROFILE, SPIN_FULL_VALIDATION_PROFILE):
        full = merge_weighted_errors(
            [
                compute_system_metrics(
                    profile, prediction, labels, True, symm_virial=True
                )
            ]
        )
        assert full["rmse_v_per_atom"] == pytest.approx((np.sqrt(1 / 3) / 2, 9))
        assert full["mae_s"] == pytest.approx((1 / 24, 9))


def test_spin_fixed_types_without_magnetic_sites() -> None:
    """Identical type rows omit magnetic errors on excluded sites."""
    result = compute_system_metrics(
        SPIN_FULL_VALIDATION_PROFILE,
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
        compute_system_metrics(
            SPIN_FULL_VALIDATION_PROFILE,
            {"force": np.zeros((1, 6))},
            {"type": np.array([[0, -1]]), "find_force_mag": 1.0},
            has_pbc=False,
        )
