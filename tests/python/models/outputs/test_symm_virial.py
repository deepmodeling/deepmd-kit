# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symmetric virial supervision and evaluation share a tensor convention."""

from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import numpy as np
import pytest

from deepmd.cli.main import (
    parse_args,
)
from deepmd.evaluation.dataset import (
    ChunkContext,
)
from deepmd.evaluation.energy import (
    EnergyTester,
)
from deepmd.evaluation.metrics import (
    ENERGY_FULL_VALIDATION_PROFILE,
    SPIN_FULL_VALIDATION_PROFILE,
    compute_energy_type_metrics,
)
from deepmd.evaluation.reduction import (
    merge_weighted_errors,
)
from deepmd.train.loss.ener import (
    EnergyLoss,
)
from deepmd.train.loss.ener_spin import (
    EnergySpinLoss,
)


def _loss(spin: bool, symm: bool, loss_func: str = "mse") -> EnergyLoss:
    kwargs = {
        "starter_learning_rate": 1.0,
        "start_pref_e": 0.0,
        "limit_pref_e": 0.0,
        "start_pref_v": 1.0,
        "limit_pref_v": 1.0,
        "loss_func": loss_func,
        "symm_virial": symm,
    }
    if spin:
        return EnergySpinLoss(**kwargs)
    return EnergyLoss(**kwargs, start_pref_f=0.0, limit_pref_f=0.0)


@pytest.mark.parametrize(("spin", "loss_func"), [(False, "mse"), (True, "mae")])
def test_antisymmetric_virial_is_optional(spin: bool, loss_func: str) -> None:
    prediction = np.array([[1.0, 5.0, 0.0, -1.0, 2.0, 0.0, 0.0, 0.0, 3.0]])
    label = np.array([[1.0, 2.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 3.0]])
    original = prediction.copy()
    model = {"energy": np.zeros((1, 1)), "virial": prediction}
    labels = {"virial": label, "find_virial": 1.0}
    for enabled in (False, True):
        loss_fn = _loss(spin, enabled, loss_func)
        value, metrics = loss_fn(1.0, 2, model, labels)
        assert (value == 0) == enabled
        assert (metrics[f"{'rmse' if loss_func == 'mse' else 'mae'}_v"] == 0) == enabled
    np.testing.assert_array_equal(prediction, original)


def test_symmetric_metrics_use_nine_components() -> None:
    prediction = {"energy": np.zeros((1, 1)), "virial": np.eye(3).reshape(1, 9)}
    labels = {
        "find_virial": 1.0,
        "virial": np.zeros((1, 9)),
        "box": (2 * np.eye(3)).reshape(1, 9),
    }
    totals = compute_energy_type_metrics(
        prediction,
        labels,
        2,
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
            [
                profile.compute_system_metrics(
                    prediction, labels, 2, True, symm_virial=True
                )
            ]
        )
        assert full["rmse_v_per_atom"] == pytest.approx((np.sqrt(1 / 3) / 2, 9))
        assert full["mae_s"] == pytest.approx((1 / 24, 9))


def test_test_metrics_and_details_share_projection(tmp_path: Path) -> None:
    prediction = {
        "energy": np.zeros((1, 1)),
        "force": np.zeros((1, 6)),
        "virial": np.array([[0.0, 3.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
    }
    tester = EnergyTester(predict=lambda *args, **kwargs: prediction, symm_virial=True)
    labels = {
        "coord": np.zeros((1, 6)),
        "type": np.zeros((1, 2), dtype=np.int32),
        "box": (2 * np.eye(3)).reshape(1, 9),
        "energy": np.zeros((1, 1)),
        "force": np.zeros((1, 6)),
        "virial": np.zeros((1, 9)),
        "find_energy": 1.0,
        "find_force": 1.0,
        "find_virial": 1.0,
    }
    context = ChunkContext("test", str(tmp_path / "detail"))
    result = tester.evaluate_chunk(
        SimpleNamespace(pbc=True, mixed_type=False), labels, context
    )
    assert merge_weighted_errors([result])["mae_v"][0] == pytest.approx(2 / 9)
    values = np.loadtxt(tmp_path / "detail.v.out").reshape(1, -1)
    np.testing.assert_allclose(
        values[:, 9:].reshape(3, 3), [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    )
    assert "symm_v=1" in (tmp_path / "detail.v.out").read_text()
    assert "symm_v=1" in (tmp_path / "detail.s.out").read_text()
    np.testing.assert_array_equal(labels["virial"], np.zeros((1, 9)))
    assert parse_args(
        ["test", "-m", "model.pt2", "-s", "data", "--symm-virial"]
    ).symm_virial
    assert not parse_args(["test", "-m", "model.pt2", "-s", "data"]).symm_virial


@pytest.mark.parametrize("spin", [False, True])
def test_loss_schema_defaults_to_full_virial(spin: bool) -> None:
    from dargs import (
        Argument,
    )

    from deepmd.config.arguments.loss import (
        loss_ener,
        loss_ener_spin,
    )

    schema = Argument("loss", dict, (loss_ener_spin if spin else loss_ener)())
    assert schema.normalize_value({})["symm_virial"] is False
    enabled = schema.normalize_value({"symm_virial": True})
    schema.check_value(enabled, strict=True)
    assert enabled["symm_virial"] is True
