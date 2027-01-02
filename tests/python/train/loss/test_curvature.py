# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full and projected Hessian supervision."""

import numpy as np
import pytest
import torch

from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.sampling.npy.stream import (
    DeepmdData,
)
from tests.cases.data.paths import (
    EXAMPLES,
)


def test_projected_hessian_matches_full_mse() -> None:
    """Orthogonal sign probes recover the full per-frame MSE and its gradient."""
    from scipy.linalg import (
        hadamard,
    )

    options = {
        "starter_learning_rate": 1e-3,
        "start_pref_f": 0.0,
        "limit_pref_f": 0.0,
        "loss_func": "mae",
    }
    loss = EnergyLoss(
        **options,
        f_use_norm=True,
        start_pref_h=4.0,
        limit_pref_h=0.0,
        hvp={"num_probes": 8},
    )
    assert {r.key for r in loss.label_requirement} == {"energy", "hvp_probe", "hvp"}
    assert tuple(loss.training_metrics) == ("rmse", "mae_e", "rmse_hvp")
    h = torch.arange(72, dtype=torch.float64).reshape(2, 6, 6).requires_grad_()
    mask = torch.tensor([[False, True], [True, True]])
    signs = h.new_tensor(hadamard(8)[:6])
    probes = signs * mask.repeat_interleave(3, dim=1)[..., None]
    products = (h @ probes).reshape(2, 2, 3, 8)
    expected = (h[0, 3:, 3:].square().mean() + h[1].square().mean()) / 2
    expected_grad = torch.autograd.grad(2 * expected, h)[0]
    for flat in (False, True):
        pred = {"energy": h.new_zeros(2), "hvp": products}
        if flat:
            pred.update(hvp=products[mask], n_node=mask.sum(1))
        else:
            pred["mask"] = mask
        labels = {
            "energy": pred["energy"],
            "find_energy": 1.0,
            "hvp": torch.zeros_like(pred["hvp"]),
        }
        value, metrics = loss(5e-4, 3 if flat else 2, pred, labels)
        torch.testing.assert_close(metrics["rmse_hvp"], expected.sqrt())
        torch.testing.assert_close(value, 2 * expected)
        actual_grad = torch.autograd.grad(value, h, retain_graph=True)[0]
        torch.testing.assert_close(actual_grad, expected_grad)

        labels["frame_mask"] = torch.zeros_like(mask[:, 0])
        value, metrics = loss(5e-4, 3 if flat else 2, pred, labels)
        assert value == 0 and metrics["rmse_hvp"].isnan()
        (gradient,) = torch.autograd.grad(value, h, retain_graph=True)
        torch.testing.assert_close(gradient, torch.zeros_like(h))


@pytest.mark.parametrize("loss_func", ["mse", "mae"])
def test_full_hessian_excludes_both_pair_axes(loss_func: str) -> None:
    """The denominator counts Cartesian pairs per frame, including diagonal entries."""
    loss = EnergyLoss(
        1.0,
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        start_pref_h=2.0,
        loss_func=loss_func,
    )
    assert loss.required_outputs == {"hessian"}
    mask = torch.tensor([[False, True], [True, True], [True, False]])
    h = torch.arange(108, dtype=torch.float64).reshape(3, 6, 6).requires_grad_()
    labels = torch.zeros_like(h)
    labels[0, :3, :] = labels[0, :, :3] = labels[2] = torch.nan
    value, metrics = loss(
        1.0,
        2,
        {"hessian": h, "mask": mask},
        {"hessian": labels.flatten(1), "find_hessian": h.new_tensor([1, 1, 0])},
        mae=True,
    )
    blocks = h[0, 3:, 3:], h[1]
    mse = sum(block.square().mean() for block in blocks) / 2
    mae = sum(block.abs().mean() for block in blocks) / 2
    reference = 2 * (mae if loss_func == "mae" else mse)
    torch.testing.assert_close(value, reference)
    torch.testing.assert_close(metrics["rmse_h"], mse.sqrt())
    torch.testing.assert_close(metrics["mae_h"], mae)
    torch.testing.assert_close(
        torch.autograd.grad(value, h), torch.autograd.grad(reference, h)
    )


@pytest.mark.parametrize(("name", "frames"), [("H8C4N2O", 11), ("H10C5N2O", 9)])
def test_full_hessian_data_contract(name: str, frames: int) -> None:
    """Check the force response to rigid rotations after sorting both axes."""
    system = EXAMPLES / "datasets" / "hessian-rhf" / name
    data = DeepmdData(str(system), type_map=["C", "H", "N", "O"])
    data.add_data_requirements(EnergyLoss(1.0, start_pref_h=1.0).label_requirement)
    dim = 3 * data.natoms
    assert data.get_batch(2)["hessian"].shape == (2, dim**2)
    batch = data.get_test()
    x = batch["coord"].reshape(frames, data.natoms, 3)
    f = batch["force"].reshape(x.shape)
    h = batch["hessian"].reshape(frames, dim, dim)

    # A rigid rotation gives dF = cross(axis, F) and dx = cross(axis, x).
    # The Hessian of the energy therefore satisfies H @ dx = -dF.
    x = x - x.mean(axis=1, keepdims=True)
    for axis in np.eye(3):
        dx = np.cross(axis, x).reshape(frames, dim)
        df = np.cross(axis, f).reshape(frames, dim)
        residual = np.einsum("fij,fj->fi", h, dx) + df
        assert np.all(
            np.linalg.norm(residual, axis=1) < 2e-5 * np.linalg.norm(df, axis=1)
        )


def test_invalid_energy_loss_options() -> None:
    with pytest.raises(RuntimeError, match="Huber loss is not implemented"):
        EnergyLoss(1.0, start_pref_h=1.0, loss_func="huber")
    with pytest.raises(ValueError, match="loss_func"):
        EnergyLoss(1.0, loss_func="unknown")
