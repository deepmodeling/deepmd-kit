# SPDX-License-Identifier: LGPL-3.0-or-later
"""Learned task conditioning, independent of the number and order of heads."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.fitting.dpa4_ener import SeZMEnergyFittingNet as NativeFitting
from deepmd.pt_expt.fitting.dpa4_ener import (
    SeZMEnergyFittingNet,
)
from deepmd.pt_expt.utils.env import (
    DEVICE,
)


def fitting(task="A", **kwargs):
    obj = SeZMEnergyFittingNet(
        2,
        4,
        neuron=[8],
        task_embedding={"type": "embedding", "dim": 3},
        seed=43,
        precision="float64",
        **kwargs,
    ).to(DEVICE)
    obj.initialize_task_embedding(task)
    return obj


def inputs():
    x = torch.arange(24, dtype=torch.float64, device=DEVICE).reshape(2, 3, 4) / 20
    atype = torch.tensor([[0, 1, 0], [1, 0, 1]], device=DEVICE)
    return x, atype


@pytest.mark.parametrize("vacuum_ref", [False, True])
def test_gradient_through_force_and_roundtrip(vacuum_ref):
    fit = fitting(vacuum_ref=vacuum_ref)
    x, atype = inputs()
    x = x.clone().requires_grad_()
    vacuum = torch.zeros(2, 4, dtype=x.dtype, device=DEVICE) if vacuum_ref else None
    energy = fit(x.square(), atype, vacuum_descriptor=vacuum)["energy"]
    force = -torch.autograd.grad(energy.sum(), x, create_graph=True)[0]
    task_parameters = [
        fit.case_embd,
        *fit.task_layer1.parameters(),
        *fit.task_layer2.parameters(),
    ]
    force_gradients = torch.autograd.grad(
        force.square().sum(), task_parameters, retain_graph=True
    )
    for gradient in force_gradients:
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    (energy.square().sum() + force.square().sum()).backward()
    assert isinstance(fit.case_embd, torch.nn.Parameter)
    assert fit.case_embd.grad is not None and torch.isfinite(fit.case_embd.grad).all()
    assert fit.case_embd.grad.abs().max() > 0
    record = fit.serialize()
    assert record["@version"] == 6
    assert record["dim_case_embd"] == 0 and record["task_embedding"] == {
        "type": "embedding",
        "dim": 3,
    }
    restored = SeZMEnergyFittingNet.deserialize(record).to(DEVICE)
    assert isinstance(restored.case_embd, torch.nn.Parameter)
    torch.testing.assert_close(restored.case_embd, fit.case_embd)
    torch.testing.assert_close(
        restored(x.square(), atype, vacuum_descriptor=vacuum)["energy"], energy
    )
    numpy = NativeFitting.deserialize(record)
    expected = numpy.call(
        x.detach().cpu().numpy() ** 2,
        atype.cpu().numpy(),
        vacuum_descriptor=None if vacuum is None else vacuum.cpu().numpy(),
    )["energy"]
    np.testing.assert_allclose(
        energy.detach().cpu().numpy(), expected, rtol=1e-12, atol=1e-12
    )


def test_export_fold_preserves_predictions():
    fit = fitting()
    x, atype = inputs()
    before = fit(x, atype)["energy"].detach()
    fit.fold_case_embedding()
    assert fit.task_embedding is None and fit.dim_case_embd == 0
    torch.testing.assert_close(fit(x, atype)["energy"], before)
    restored = SeZMEnergyFittingNet.deserialize(fit.serialize()).to(DEVICE)
    torch.testing.assert_close(restored(x, atype)["energy"], before)


@pytest.mark.parametrize("dim", [0, -1, True])
def test_invalid_dim(dim):
    with pytest.raises(ValueError, match="positive integer"):
        SeZMEnergyFittingNet(2, 4, task_embedding={"type": "embedding", "dim": dim})


def test_rejects_incompatible_modes():
    for kwargs in [{"dim_case_embd": 2}, {"case_film_embd": True}, {"moe": {}}]:
        with pytest.raises(ValueError, match="cannot be combined"):
            fitting(**kwargs)


def test_one_hot_keeps_the_existing_computation():
    kwargs = {"neuron": [8], "seed": 43, "precision": "float64"}
    typed = SeZMEnergyFittingNet(
        2, 4, task_embedding={"type": "one-hot", "dim": 2}, **kwargs
    ).to(DEVICE)
    legacy = SeZMEnergyFittingNet(2, 4, dim_case_embd=2, **kwargs).to(DEVICE)
    for model in (typed, legacy):
        model.set_case_embd(1)
    x, atype = inputs()
    torch.testing.assert_close(
        typed(x, atype)["energy"], legacy(x, atype)["energy"], rtol=0, atol=0
    )
    assert typed.serialize()["@version"] == 5
