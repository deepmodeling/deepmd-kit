# SPDX-License-Identifier: LGPL-3.0-or-later
"""Independent selections for spin and ordinary force supervision."""

import pytest
import torch

from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.potential.spin import (
    EnergySpinLoss,
)


@pytest.mark.parametrize("mode", ["mse", "mae"])
def test_magnetic_and_real_force_masks(mode: str) -> None:
    """One energy-excluded atom retains its magnetic force, one real atom has no spin."""
    loss = EnergySpinLoss(
        start_pref_fr=1.0,
        start_pref_fm=2.0,
        start_pref_pf=3.0,
        relative_f=1.0,
        loss_func=mode,
    )
    assert {r.key for r in loss.label_requirement} == {
        "force",
        "force_mag",
        "atom_pref",
    }
    assert loss.required_outputs == {"force", "force_mag", "mask_mag"}
    nan = torch.nan
    force = torch.zeros(
        (2, 2, 3), dtype=torch.float64, device=default_device(), requires_grad=True
    )
    field = torch.zeros_like(force, requires_grad=True)
    model = {
        "force": force,
        "force_mag": field,
        "mask": force.new_tensor([[1, 0], [1, 0]]),
        "mask_mag": force.new_tensor([[[0], [1]], [[1], [0]]]),
    }
    labels = {
        "force": force.new_tensor([[3, 0, 0, nan, nan, nan], [0, 0, 0, nan, nan, nan]]),
        "force_mag": force.new_tensor(
            [[nan, nan, nan, 0, 2, 0], [0, 0, 3, nan, nan, nan]]
        ),
        "atom_pref": force.new_tensor([[2, 2, 2, nan, nan, nan], [nan] * 6]),
        "find_force": True,
        "find_force_mag": True,
        "find_atom_pref": force.new_tensor([1, 0]),
    }
    supervised = {}
    value, metrics = loss(1.0, 2, model, labels, supervised_positions=supervised)
    assert supervised.keys() == {"force", "force_mag"}
    torch.testing.assert_close(supervised["force"], model["mask"].bool())
    torch.testing.assert_close(
        supervised["force_mag"], model["mask_mag"][..., 0].bool()
    )
    power = 2 if mode == "mse" else 1
    real = ((3 - force[0, 0, 0]) / 4).pow(power)
    magnetic = (2 - field[0, 1, 1]).pow(power) + (3 - field[1, 0, 2]).pow(power)
    expected = real / 6 + 2 * magnetic / 6 + 3 * 2 * real / 3
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(
        torch.autograd.grad(value, (force, field)),
        torch.autograd.grad(expected, (force, field)),
    )
    prefix = "rmse" if power == 2 else "mae"
    assert metrics[f"{prefix}_pf"].item() == pytest.approx(
        (2 * 0.75**power / 3) ** (1 / power)
    )


def test_empty_magnetic_mask_and_missing_label() -> None:
    """Empty magnetic selections have no gradient path. Missing labels report NaN."""
    loss = EnergySpinLoss(start_pref_fm=1.0)
    field = torch.ones((2, 3), device=default_device(), requires_grad=True)
    model = {
        "force_mag": field,
        "mask_mag": field.new_zeros((2, 1)),
        "n_node": field.new_tensor([2]).long(),
    }
    for found in (True, False):
        labels = {
            "force_mag": torch.full_like(field, torch.nan),
            "find_force_mag": found,
        }
        supervised = {}
        value, metrics = loss(
            1.0, 2, model, labels, mae=True, supervised_positions=supervised
        )
        assert value.item() == 0
        if found:
            assert not supervised["force_mag"].any()
            assert not value.requires_grad
        else:
            assert not supervised and not value.requires_grad
        for key in ("rmse_fm", "mae_fm"):
            assert metrics[key].item() == 0 if found else metrics[key].isnan()
