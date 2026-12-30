# SPDX-License-Identifier: LGPL-3.0-or-later
"""Weighted tensor objectives and their prediction gradients."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.loss.tensor import (
    TensorLoss,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from ...common.test_mixins import (
    get_tols,
)
from ...seed import (
    GLOBAL_SEED,
)


class TestTensorLoss:
    @pytest.mark.parametrize("prec", ["float64", "float32"])
    def test_with_atomic_weight(self, prec: str) -> None:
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
            k: torch.tensor(v, device=DEVICE, requires_grad=True)
            for k, v in pred.items()
        }
        targets = {k: torch.tensor(v, device=DEVICE) for k, v in labels.items()}
        restored = TensorLoss.deserialize(objective.serialize())
        loss, metrics = restored(1e-3, natoms, model, targets)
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
