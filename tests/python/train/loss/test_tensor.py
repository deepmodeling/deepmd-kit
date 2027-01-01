# SPDX-License-Identifier: LGPL-3.0-or-later
"""Weighted tensor objectives and their prediction gradients."""

import numpy as np
import pytest
import torch

from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.train.loss import (
    TensorLoss,
)

from ....cases.seed import (
    GLOBAL_SEED,
)
from ...support.precision import (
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
        k: torch.tensor(v, device=DEVICE, requires_grad=True) for k, v in pred.items()
    }
    targets = {k: torch.tensor(v, device=DEVICE) for k, v in labels.items()}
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
        torch.arange(54, dtype=torch.float64, device=DEVICE)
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
    mask = torch.ones((1, natoms), dtype=dtype, device=DEVICE)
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


def test_density_excludes_empty_grids_and_padding() -> None:
    """A real zero density counts. A missing point or frame contributes no gradient."""
    from deepmd.train.loss import (
        GridDensityLoss,
    )

    pred = torch.tensor(
        [[torch.nan] * 2, [3.0, torch.nan], [1.0, 0.0], [torch.nan] * 2],
        dtype=torch.float64,
        device=DEVICE,
        requires_grad=True,
    )
    loss = GridDensityLoss(start_pref_d=3.0, limit_pref_d=1.0)
    mask = pred.new_tensor([[0, 0], [1, 0], [1, 1], [1, 1]])
    labels = {
        "density": torch.zeros_like(pred),
        "frame_mask": pred.new_tensor([1, 1, 1, 0]),
    }
    value, metrics = loss(0.5, 19, {"density": pred, "mask": mask}, labels)
    assert value.item() == 9.5
    assert metrics["rmse_d"].item() == pytest.approx(np.sqrt(4.75))
    assert metrics["mae_d"].item() == 1.75
    value.backward()
    torch.testing.assert_close(
        pred.grad, pred.new_tensor([[0.0, 0.0], [6.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    )


def _readout_model(fitting: dict) -> torch.nn.Module:
    """Build a small model sharing one descriptor across distinct output kinds."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    return get_model(
        {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [4, 4],
                "rcut": 3.0,
                "rcut_smth": 2.0,
                "neuron": [2, 4],
                "axis_neuron": 2,
                "seed": GLOBAL_SEED,
            },
            "fitting_net": {"neuron": [4], "seed": GLOBAL_SEED, **fitting},
        }
    )


def test_loss_binding_respects_output_kind() -> None:
    """Only the property objective may consume an arbitrary named frame vector."""
    from deepmd.train.loss import (
        DOSLoss,
        PropertyLoss,
        build_loss,
    )

    for kind, field, width in (
        ("ener", "force", 6),
        ("ener_spin", "energy", 1),
        ("population", "population", 4),
        ("grid_density", "density", 2),
        ("unimol", "coord_update", 3),
    ):
        model = _readout_model(
            {"type": "property", "property_name": field, "task_dim": width}
        )
        with pytest.raises(ValueError, match="property"):
            build_loss({"type": kind}, model, 1e-3)
        assert build_loss({"type": "property"}, model, 1e-3).var_name == field

    dipole = _readout_model({"type": "dipole"})
    with pytest.raises(ValueError, match="property"):
        PropertyLoss.from_config(dipole, 1e-3)
    dipole_loss = TensorLoss.from_config(dipole, 1e-3, pref=1.0, pref_atomic=1.0)
    assert dipole_loss.required_outputs == {"dipole", "global_dipole"}
    assert [(r.key, r.ndof, r.atomic) for r in dipole_loss.label_requirement] == [
        ("atomic_dipole", 3, True),
        ("dipole", 3, False),
    ]

    polar = _readout_model({"type": "polar"})
    polar_loss = TensorLoss.from_config(polar, 1e-3, pref=1.0, pref_atomic=1.0)
    assert polar_loss.required_outputs == {"polar", "global_polar"}
    assert [(r.key, r.ndof, r.atomic) for r in polar_loss.label_requirement] == [
        ("atomic_polarizability", 9, True),
        ("polarizability", 9, False),
    ]

    for task_dim in (2, 3):
        prop_dipole = _readout_model(
            {"type": "property", "property_name": "dipole", "task_dim": task_dim}
        )
        with pytest.raises(ValueError, match="dipole or polar"):
            TensorLoss.from_config(prop_dipole, 1e-3, pref=1.0, pref_atomic=1.0)
        prop_loss = PropertyLoss.from_config(prop_dipole, 1e-3)
        assert prop_loss.var_name == "dipole"
        assert prop_loss.task_dim == task_dim
        assert prop_loss.required_outputs == {"dipole"}

    prop_default = _readout_model({"type": "property", "task_dim": 2})
    with pytest.raises(ValueError, match="dipole or polar"):
        TensorLoss.from_config(prop_default, 1e-3, pref=1.0, pref_atomic=1.0)

    dos = _readout_model({"type": "dos", "numb_dos": 5})
    dos_loss = DOSLoss.from_config(
        dos,
        1e-3,
        start_pref_dos=1.0,
        limit_pref_dos=1.0,
        start_pref_ados=1.0,
        limit_pref_ados=1.0,
    )
    assert dos_loss.required_outputs == {"atom_dos", "dos"}
    assert [(r.key, r.ndof, r.atomic) for r in dos_loss.label_requirement] == [
        ("atom_dos", 5, True),
        ("dos", 5, False),
    ]

    prop_dos = _readout_model(
        {"type": "property", "property_name": "dos", "task_dim": 5}
    )
    with pytest.raises(ValueError, match="DOS model"):
        DOSLoss.from_config(prop_dos, 1e-3, start_pref_dos=1.0, limit_pref_dos=1.0)

    with pytest.raises(ValueError, match="global_tensor_name"):
        TensorLoss("property", 2, "dipole", pref=1.0)

    custom = TensorLoss(
        "quadrupole", 5, "quadrupole", pref=1.0, global_tensor_name="global_quadrupole"
    )
    assert custom.required_outputs == {"global_quadrupole"}
