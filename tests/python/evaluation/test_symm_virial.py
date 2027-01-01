# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symmetric virial and stress metrics match their projection in detail files."""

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
from deepmd.metrics.errors import (
    compute_energy_type_metrics,
)
from deepmd.metrics.reduction import (
    MetricTotal,
    merge_weighted_errors,
)
from deepmd.metrics.validation import (
    ENERGY_FULL_VALIDATION_PROFILE,
    SPIN_FULL_VALIDATION_PROFILE,
)


def test_symmetric_metrics_use_nine_components() -> None:
    prediction = {"energy": np.zeros((1, 1)), "virial": np.eye(3).reshape(1, 9)}
    labels = {
        "type": np.zeros((1, 2), dtype=np.int32),
        "find_virial": 1.0,
        "virial": np.zeros((1, 9)),
        "box": (2 * np.eye(3)).reshape(1, 9),
    }
    totals = compute_energy_type_metrics(
        prediction,
        labels,
        True,
        symm_virial=True,
        metric_keys={"virial": ("mae_v", "rmse_v"), "stress": ("mae_s", "rmse_s")},
    )
    result = merge_weighted_errors([totals])
    assert result["mae_v"] == pytest.approx((1 / 3, 9))
    assert result["rmse_v"] == pytest.approx((np.sqrt(1 / 3), 9))
    assert result["mae_s"] == pytest.approx((1 / 24, 9))
    for profile in (ENERGY_FULL_VALIDATION_PROFILE, SPIN_FULL_VALIDATION_PROFILE):
        full = merge_weighted_errors(
            [profile.compute_system_metrics(prediction, labels, True, symm_virial=True)]
        )
        assert full["rmse_v_per_atom"] == pytest.approx((np.sqrt(1 / 3) / 2, 9))
        assert full["mae_s"] == pytest.approx((1 / 24, 9))


def test_metrics_and_details_share_projection(tmp_path: Path) -> None:
    prediction = {
        "energy": np.zeros((1, 1)),
        "force": np.zeros((1, 6)),
        "virial": np.array([[0.0, 3.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
    }
    tester = EnergyTester(
        predict=lambda coord, box, atype, **kwargs: prediction,
        symm_virial=True,
        available_outputs=frozenset(prediction),
    )
    labels = {
        "coord": np.zeros((1, 6)),
        "type": np.zeros((1, 2), dtype=np.int32),
        "box": (2 * np.eye(3)).reshape(1, 9),
        "energy": np.zeros((1, 1)),
        "force": np.zeros((1, 6)),
        "virial": np.array([[0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        "find_energy": 1.0,
        "find_force": 1.0,
        "find_virial": 1.0,
    }
    actual = prediction["virial"].copy()
    target = labels["virial"].copy()
    context = ChunkContext("test", tmp_path / "detail")
    result = tester.evaluate_chunk(
        SimpleNamespace(pbc=True, mixed_type=False), labels, context
    )
    metrics = merge_weighted_errors([result])
    predicted = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0])
    reference = 2 * predicted
    for suffix, scale in (("v", 1.0), ("s", -1 / 8)):
        path = tmp_path / f"detail.{suffix}.out"
        assert "symm_v=1" in path.read_text()
        np.testing.assert_allclose(
            np.loadtxt(path), scale * np.r_[reference, predicted]
        )
        assert metrics[f"mae_{suffix}"] == pytest.approx((abs(scale) * 2 / 9, 9))
        assert metrics[f"rmse_{suffix}"] == pytest.approx(
            (abs(scale) * np.sqrt(2 / 9), 9)
        )
    np.testing.assert_array_equal(labels["virial"], target)
    np.testing.assert_array_equal(prediction["virial"], actual)


@pytest.mark.parametrize("symmetric", [False, True])
def test_mixed_precision_equal_virials(tmp_path: Path, symmetric: bool) -> None:
    virial = np.array([[1, 1.7, 4, 0.2, 0, 0, 0.5, -0.2, 3]], dtype=np.float32)
    prediction = {"energy": np.zeros((1, 1)), "virial": virial.astype(np.float64)}
    tester = EnergyTester(
        predict=lambda coord, box, atype, **kwargs: prediction,
        symm_virial=symmetric,
        available_outputs=frozenset(prediction),
    )
    labels = {
        "coord": np.zeros((1, 3)),
        "type": np.zeros((1, 1), dtype=np.int32),
        "box": (3 * np.eye(3, dtype=np.float32)).reshape(1, 9),
        "energy": prediction["energy"],
        "virial": virial,
        "find_virial": 1.0,
    }
    totals = tester.evaluate_chunk(
        SimpleNamespace(pbc=True, mixed_type=False),
        labels,
        ChunkContext("test", tmp_path / "detail"),
    )
    for suffix in ("v", "s"):
        assert totals[f"rmse_{suffix}"] == MetricTotal(0.0, 9, "rms")
        row = np.loadtxt(tmp_path / f"detail.{suffix}.out")
        np.testing.assert_array_equal(row[:9], row[9:])
