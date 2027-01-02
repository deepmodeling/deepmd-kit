# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.properties.tensor import (
    TensorLoss,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.support.numerics.precision import (
    get_tols,
)


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_with_atomic_weight(prec: str) -> None:
    """Atomic weights scale local residuals before squaring."""
    rng = np.random.default_rng(GLOBAL_SEED + 1)
    nframes, natoms = 2, 6
    pred = {
        "dipole": rng.random((nframes, natoms, 3)).astype(prec),
        "global_dipole": rng.random((nframes, 3)).astype(prec),
    }
    labels = {
        "atom_dipole": rng.random((nframes, natoms, 3)).astype(prec),
        "dipole": rng.random((nframes, 3)).astype(prec),
        "find_atom_dipole": np.array(1.0, dtype=prec),
        "find_dipole": np.array(1.0, dtype=prec),
        "atom_weight": rng.random((nframes, natoms)).astype(prec),
    }
    labels["atom_weight"][0, :2] = [0.0, 2.0]
    pref_atomic, pref = 1.5, 0.25
    objective = TensorLoss(
        tensor_name="dipole",
        tensor_size=3,
        label_name="dipole",
        pref_atomic=pref_atomic,
        pref=pref,
        enable_atomic_weight=True,
    )

    # Zero-weight sites still count in the local component mean.
    local = pred["dipole"] - labels["atom_dipole"]
    total = pred["global_dipole"] - labels["dipole"]
    weight_sq = labels["atom_weight"][..., None] ** 2
    local_mse = np.mean(weight_sq * local**2)
    global_mse = np.mean(total**2)
    expected = pref_atomic * local_mse + pref * global_mse
    rtol, atol = get_tols(prec)
    value, _ = objective(1e-3, natoms, pred, labels)
    np.testing.assert_allclose(value, expected, rtol=rtol, atol=atol)

    model = {
        k: torch.tensor(v, device=default_device(), requires_grad=True)
        for k, v in pred.items()
    }
    targets = {k: torch.tensor(v, device=default_device()) for k, v in labels.items()}
    loss, metrics = objective(1e-3, natoms, model, targets)
    assert loss.shape == ()
    grad_local, grad_total = torch.autograd.grad(
        loss, (model["dipole"], model["global_dipole"])
    )

    # Only the global display metric is normalized per atom.
    for actual, reference in (
        (loss, expected),
        (metrics["rmse_local_dipole"], np.sqrt(local_mse)),
        (metrics["rmse_global_dipole"], np.sqrt(global_mse) / natoms),
        (grad_local, 2 * pref_atomic * weight_sq * local / local.size),
        (grad_total, 2 * pref * total / total.size),
    ):
        np.testing.assert_allclose(
            actual.detach().cpu().numpy(), reference, rtol=rtol, atol=atol
        )


def test_polar_tensor_axes_and_frame_selection() -> None:
    """Resolve a 3-by-3 tensor against flattened labels, preserving component order."""
    loss = TensorLoss("polar", 9, "polarizability", pref_atomic=2.0, pref=1.0)
    assert loss.required_outputs == {"polar", "global_polar"}
    assert {r.key for r in loss.label_requirement} == {
        "atomic_polarizability",
        "polarizability",
    }
    local = (
        torch.arange(54, dtype=torch.float64, device=default_device())
        .reshape(3, 2, 3, 3)
        .requires_grad_()
    )
    global_ = local.new_zeros((3, 3, 3), requires_grad=True)
    local_labels = local.detach().clone()
    local_labels[0] = torch.nan
    local_labels[1, 0, 1, 2] += 3.0
    local_labels[1, 1] = local_labels[2] = torch.nan
    total_labels = global_.detach().clone()
    total_labels[0] = torch.nan
    total_labels[1, 0, 1] = 3.0
    total_labels[2, 1, 0] = -6.0
    labels = {
        "atom_polarizability": local_labels.flatten(1),
        "polarizability": total_labels.flatten(1),
        "find_atom_polarizability": local.new_tensor([1, 1, 0]),
        "find_polarizability": True,
    }
    model = {
        "polar": local,
        "global_polar": global_,
        "mask": local.new_tensor([[0, 0], [1, 0], [1, 1]]),
    }
    value, metrics = loss(1.0, 2, model, labels)
    assert value.item() == 4.5
    assert (
        metrics["rmse_local_polar"].item() == metrics["rmse_global_polar"].item() == 1.0
    )
    value.backward()
    expected = torch.zeros_like(local)
    expected[1, 0, 1, 2] = -4.0 / 3.0
    torch.testing.assert_close(local.grad, expected)
    expected = torch.zeros_like(global_)
    expected[1, 0, 1], expected[2, 1, 0] = -1.0 / 3.0, 2.0 / 3.0
    torch.testing.assert_close(global_.grad, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_large_tensor_counts(dtype: torch.dtype) -> None:
    """Accumulate counts above the half-precision finite range."""
    natoms = 65537
    loss = TensorLoss("dipole", 3, "dipole", pref=1.0, pref_atomic=1.0)
    mask = torch.ones((1, natoms), dtype=dtype, device=default_device())
    pred = {
        "dipole": (300 * mask[..., None]).expand(-1, -1, 3),
        "global_dipole": mask[:, :3],
        "mask": mask,
    }
    labels = {
        "atom_dipole": torch.zeros_like(pred["dipole"]),
        "find_atom_dipole": True,
        "dipole": torch.zeros_like(pred["global_dipole"]),
        "find_dipole": True,
    }
    value, metrics = loss(1.0, natoms, pred, labels)
    assert value.item() == pytest.approx(90001)
    assert metrics["rmse_global_dipole"].item() == pytest.approx(1 / natoms)
    assert metrics["rmse_local_dipole"].item() == pytest.approx(300)


def test_strict_arrays_preserve_visible_nonfinite_values() -> None:
    """A nonfinite residual in a selected frame remains observable."""
    xp = pytest.importorskip("array_api_strict")
    loss = TensorLoss("dipole", 3, "dipole", pref=1.0)
    mask = xp.asarray([[False, False], [True, True]])
    model = {"mask": mask, "global_dipole": xp.asarray([[np.nan] * 3, [2.0] * 3])}
    labels = {"find_dipole": True, "dipole": xp.zeros((2, 3))}
    value, metrics = loss(1.0, 2, model, labels)
    assert float(value) == 4
    assert float(metrics["rmse_global_dipole"]) == 1
    model["mask"] = xp.ones_like(mask)
    value, metrics = loss(1.0, 2, model, labels)
    assert xp.isnan(value) and xp.isnan(metrics["rmse_global_dipole"])
