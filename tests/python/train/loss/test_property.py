# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-atom normalization, output statistics and physical diagnostics."""

import numpy as np
import pytest
import torch

from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.train.loss import (
    PropertyLoss,
)


def test_constant_property_scale() -> None:
    """A constant column retains unit weight unless explicitly rescaled."""

    def tensor(values: list) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float64, device=DEVICE)

    pred = tensor([[8, 12], [2, 2], [np.nan, np.nan]]).requires_grad_()
    model = {
        "volume": pred,
        "mask": tensor([[1, 1], [1, 0], [0, 0]]),
        "_out_bias": tensor([1e25, 1e25]),
        "_out_std": tensor([0, 2]),
    }
    labels = {
        "volume": tensor([[6, 4], [3, 6], [np.nan, np.nan]]),
    }
    # Per-atom residuals are (1, 4) and (-1, -4). Doubling both
    # normalization scales divides the MSE and its gradient by four.
    for scale, factor in ((None, 1.0), ([2.0, 4.0], 0.25)):
        loss = PropertyLoss(2, "volume", loss_func="mse", out_std=scale)
        value, metrics = loss(1.0, 2, model, labels)
        (gradient,) = torch.autograd.grad(value, pred)
        assert value.item() == 10.0 * factor
        assert metrics["mae"].item() == 2.5
        torch.testing.assert_close(
            gradient, factor * tensor([[1, 1], [-2, -2], [0, 0]])
        )
    with pytest.raises(ValueError, match="out_std"):
        PropertyLoss(2, "volume", out_std=[0.0, 2.0])


@pytest.mark.parametrize(
    ("mode", "objective"),
    [
        ("smooth_mae", 1.625),
        ("mae", 2.5),
        ("mse", 4.25),
        ("rmse", np.sqrt(4.25 / 2)),
        ("mape", (1 / 1.001 + 2 / 2.001) / 2),
    ],
)
def test_intensive_property_reports_unscaled_errors(
    mode: str, objective: float
) -> None:
    """Only the objective uses the model scale. MAPE uses unscaled labels."""
    loss = PropertyLoss(
        2,
        "gap",
        loss_func=mode,
        metric=["mse", "mae", "rmse", "smooth_mae", "mape"],
        intensive=True,
        out_std=[2, 1],
    )
    prediction = torch.tensor(
        [[2.0, 4.0]], dtype=torch.float64, device=DEVICE, requires_grad=True
    )
    label = {"gap": prediction.new_tensor([[1.0, 2.0]])}

    def evaluate(value: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model = {"gap": value, "mask": value.new_tensor([[1, 1, 0]])}
        return loss(1.0, 3, model, label)

    value, metrics = evaluate(prediction)
    assert value.item() == pytest.approx(objective)
    assert {k: v.item() for k, v in metrics.items()} == pytest.approx(
        {
            "mae": 1.5,
            "mse": 2.5,
            "rmse": np.sqrt(2.5),
            "smooth_mae": 1.0,
            "mape": (1 / 1.001 + 2 / 2.001) / 2,
        }
    )
    assert torch.autograd.gradcheck(lambda x: evaluate(x)[0], (prediction,))


def test_population_totals_exclude_unobserved_frames() -> None:
    """The spin sum and mean atom count exclude frames with no included sites."""
    from deepmd.train.loss import (
        PopulationLoss,
    )

    nan = torch.nan
    population = torch.tensor(
        [[nan, nan], [1.0, 0.0], [0.0, 0.0]], device=DEVICE, requires_grad=True
    )
    model = {
        "population": population,
        "n_node": torch.tensor([1, 2], device=DEVICE),
        "mask": population.new_tensor([0, 1, 1]),
    }
    loss = PopulationLoss(loss_func="mae", metric=["mae", "rmse"])
    value, metrics = loss(
        1.0, 3, model, {"atom_population": torch.zeros_like(population)}
    )
    # The two local terms each contribute 1 / 2. Spin and alpha totals contribute 1 each.
    assert value.item() == 3
    assert metrics["spin_total"].item() == 1
    assert metrics["mae"].item() == 0.25
    assert metrics["rmse"].item() == 0.5
    value.backward()
    torch.testing.assert_close(
        population.grad, population.new_tensor([[0.0, 0.0], [3.0, -1.5], [2.0, -1.0]])
    )
