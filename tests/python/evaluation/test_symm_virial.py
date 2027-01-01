# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symmetric virial and stress metrics match their projection in detail files."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd import (
    infer,
)
from deepmd.metrics.errors import (
    compute_energy_type_metrics,
)
from deepmd.metrics.reduction import (
    merge_weighted_errors,
)
from deepmd.metrics.validation import (
    ENERGY_FULL_VALIDATION_PROFILE,
    SPIN_FULL_VALIDATION_PROFILE,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.paths import (
    REFERENCE,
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


@pytest.mark.parametrize("symmetric", [False, True])
def test_metrics_and_details_share_projection(tmp_path: Path, symmetric: bool) -> None:
    """An antisymmetric label perturbation disappears only under projection."""
    coord = np.array([[0.0, 0, 0], [2.5, 0.2, 0]])
    cell = np.eye(3) * 15
    (tmp_path / "type.raw").write_text("0 1")
    data = tmp_path / "set.000"
    data.mkdir()
    np.save(data / "coord.npy", coord[None])
    np.save(data / "box.npy", cell[None])
    with infer.open_session(REFERENCE / "pt_expt" / "trained.pt") as session:
        frames = AtomicFrames(coord, np.array([0, 1]), pbc=True, cell=cell)
        prediction = session.predict(frames, outputs=("virial",))["virial"][0]
        delta = np.array([[0.0, 3.0, 0], [-1.0, 0, 0], [0, 0, 0]])
        reference = prediction + delta
        np.save(data / "virial.npy", reference[None])
        report = infer.evaluate_dataset(
            session, tmp_path, symm_virial=symmetric, detail_file=tmp_path / "detail"
        )
    if symmetric:
        reference = (reference + reference.T) / 2
        prediction = (prediction + prediction.T) / 2
        delta = (delta + delta.T) / 2
    for suffix, scale in (("v", 1.0), ("s", -1 / 15**3)):
        path = tmp_path / f"detail.{suffix}.out"
        assert ("symm_v=1" in path.read_text()) == symmetric
        np.testing.assert_allclose(
            np.loadtxt(path)[-18:], scale * np.r_[reference.ravel(), prediction.ravel()]
        )
        error = report.metrics[f"rmse_{suffix}"]
        assert (error.value, error.weight) == pytest.approx(
            (np.sqrt(np.mean((delta * scale) ** 2)), 9)
        )
