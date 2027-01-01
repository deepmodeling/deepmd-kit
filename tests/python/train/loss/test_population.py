# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest
import torch

from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.properties.population import (
    PopulationLoss,
)


def test_population_totals_exclude_unobserved_frames() -> None:
    """The spin sum and mean atom count exclude frames with no included sites."""
    nan = torch.nan
    population = torch.tensor(
        [[nan, nan], [1.0, 0.0], [0.0, 0.0]],
        device=default_device(),
        requires_grad=True,
    )
    model = {
        "population": population,
        "n_node": torch.tensor([1, 2], device=default_device()),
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


@pytest.mark.parametrize(
    ("prediction_dtype", "label_dtype"),
    [(torch.float16, torch.float16), (torch.float32, torch.float64)],
    ids=["half", "mixed"],
)
def test_population_totals_at_exact_fit(
    prediction_dtype: torch.dtype, label_dtype: torch.dtype
) -> None:
    """Identical populations yield zero frame residuals and gradients."""
    # The total exceeds the FP16 range and its last term is below one FP32 ULP.
    pred = torch.full((4096, 2), 20.0, dtype=prediction_dtype, device=default_device())
    pred[-1, 0] = 2.0**-10
    target = pred.to(label_dtype, copy=True)
    pred.requires_grad_()
    value, _ = PopulationLoss()(
        1.0, len(pred), {"population": pred}, {"atom_population": target}
    )
    value.backward()
    assert value.item() == 0.0
    assert torch.count_nonzero(pred.grad).item() == 0
