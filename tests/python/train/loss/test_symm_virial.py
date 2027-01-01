# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symmetric virial objectives and derivatives."""

import numpy as np
import pytest
import torch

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
        "loss_func": "mse" if loss_func == "huber" else loss_func,
        "symm_virial": symm,
    }
    if spin:
        return EnergySpinLoss(**kwargs)
    return EnergyLoss(
        **kwargs, start_pref_f=0.0, limit_pref_f=0.0, use_huber=loss_func == "huber"
    )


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


def test_symmetric_virial_at_exact_fit() -> None:
    """The shear mean is halfway between two adjacent FP32 values."""
    label = torch.zeros((1, 9), dtype=torch.float32, device="cpu")
    label[0, 1] = 1
    label[0, 3] = 1 + 2**-23
    prediction = label.double().requires_grad_()
    value, metrics = _loss(False, True, "mae")(
        1.0,
        2,
        {"virial": prediction},
        {"virial": label, "find_virial": 1.0},
    )
    assert value == metrics["mae_v"] == 0
    (gradient,) = torch.autograd.grad(value, prediction)
    assert gradient.count_nonzero() == 0


@pytest.mark.parametrize(
    "spin, mode",
    [(False, "mse"), (False, "huber"), (True, "mae")],
)
def test_virial_projection_gradients(spin: bool, mode: str) -> None:
    loss = _loss(spin, True, mode)
    virial = (
        torch.arange(9, dtype=torch.float64, device="cpu")
        .reshape(1, 9)
        .requires_grad_()
    )
    target = torch.zeros_like(virial)
    target[0, 1] = 2
    labels = {"virial": target, "find_virial": 1.0}

    def objective(value: torch.Tensor) -> torch.Tensor:
        prediction = {
            "energy": torch.zeros((1, 1), dtype=value.dtype, device="cpu"),
            "virial": value,
        }
        return loss(1.0, 2, prediction, labels)[0]

    assert torch.autograd.gradcheck(objective, (virial,))
    (gradient,) = torch.autograd.grad(objective(virial), virial, create_graph=True)
    # For two atoms the off-diagonal residual (1 + 3 - 2) / 2 is one.
    # Both entries contribute to the mean over nine Cartesian components.
    shear = {"mse": 1 / 9, "mae": 1 / 18, "huber": 0.01 / 18}[mode]
    assert gradient[0, 1].item() == pytest.approx(shear)
    torch.testing.assert_close(gradient.reshape(3, 3), gradient.reshape(3, 3).T)
    antisymmetric = torch.tensor(
        [[0.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=virial.dtype,
        device="cpu",
    )
    torch.testing.assert_close(objective(virial + antisymmetric), objective(virial))
    assert torch.isfinite(torch.autograd.functional.hessian(objective, virial)).all()
