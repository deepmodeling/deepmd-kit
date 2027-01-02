# SPDX-License-Identifier: LGPL-3.0-or-later
"""Atomic and frame spectra share labels with their cumulative sums."""

import torch

from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.properties.tensor import (
    DOSLoss,
)


def test_equal_spectra_have_no_cumulative_gradient() -> None:
    loss = DOSLoss(1.0, 3, start_pref_cdf=1.0, limit_pref_cdf=1.0)
    for dtype, magnitude in ((torch.float16, 4e4), (torch.float32, 1e8)):
        spectrum = torch.tensor(
            [[magnitude, 1, -magnitude]],
            dtype=dtype,
            device=default_device(),
            requires_grad=True,
        )
        labels = {"dos": spectrum.detach().double(), "find_dos": True}
        value, _ = loss(1.0, 1, {"dos": spectrum}, labels)
        value.backward()
        assert value.item() == 0
        assert torch.count_nonzero(spectrum.grad) == 0


def test_cumulative_spectra_follow_bin_order() -> None:
    """Use different frame and atomic selections and interpolate all four weights."""
    loss = DOSLoss(
        1.0,
        3,
        start_pref_dos=2,
        limit_pref_dos=0,
        start_pref_ados=3,
        limit_pref_ados=1,
        start_pref_cdf=4,
        limit_pref_cdf=2,
        start_pref_acdf=5,
        limit_pref_acdf=3,
    )
    assert loss.required_outputs == {"dos", "atom_dos"}
    assert [(r.key, r.ndof) for r in loss.label_requirement] == [
        ("atom_dos", 3),
        ("dos", 3),
    ]
    nan = torch.nan
    total = torch.tensor(
        [[1, 2, -3], [nan, nan, nan]],
        dtype=torch.float64,
        device=default_device(),
        requires_grad=True,
    )
    local = total.new_tensor(
        [[[1, 3, -2], [nan] * 3], [[2, 0, -1], [-1, 2, -1]]],
        requires_grad=True,
    )
    model = {
        "dos": total,
        "atom_dos": local,
        "mask": total.new_tensor([[1, 0], [1, 1]]),
    }
    labels = {
        "dos": torch.zeros_like(total),
        "find_dos": total.new_tensor([1, 0]),
        "atom_dos": torch.zeros_like(local),
        "find_atom_dos": True,
    }
    value, metrics = loss(0.5, 2, model, labels)
    # Multiplication by this matrix independently integrates consecutive bins.
    integrate = torch.ones((3, 3), dtype=total.dtype, device=default_device()).triu()
    sites = torch.cat((local[0, :1], local[1]))
    expected = (
        total[0].square().mean()
        + 2 * sites.square().mean()
        + 3 * (total[0] @ integrate).square().mean()
        + 4 * (sites @ integrate).square().mean()
    )
    torch.testing.assert_close(value, expected, rtol=1e-14, atol=0)
    torch.testing.assert_close(
        metrics["rmse_local_cdf"], (sites @ integrate).square().mean().sqrt()
    )
    torch.testing.assert_close(
        metrics["rmse_global_cdf"], total.new_tensor(10 / 3).sqrt()
    )
    torch.testing.assert_close(
        torch.autograd.grad(value, (total, local)),
        torch.autograd.grad(expected, (total, local)),
        rtol=1e-14,
        atol=1e-14,
    )
