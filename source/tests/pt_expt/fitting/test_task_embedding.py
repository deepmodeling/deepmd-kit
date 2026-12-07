# SPDX-License-Identifier: LGPL-3.0-or-later
"""Learned task conditioning, independent of the number and order of heads."""

import copy

import numpy as np
import pytest
import torch

from deepmd.dpmodel.fitting.dpa4_ener import SeZMEnergyFittingNet as NativeFitting
from deepmd.pt.model.task.sezm_ener import SeZMEnergyFittingNet as PTFitting
from deepmd.pt_expt.fitting.dpa4_ener import (
    SeZMEnergyFittingNet,
)
from deepmd.pt_expt.utils.env import (
    DEVICE,
)
from deepmd.utils.argcheck import (
    validate_task_embedding_configuration,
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


def test_constructor_registers_a_trainable_default_vector():
    fit = SeZMEnergyFittingNet(
        2, 4, task_embedding={"type": "embedding", "dim": 3}, seed=43
    )
    assert isinstance(fit.case_embd, torch.nn.Parameter)
    assert fit.case_embd.requires_grad
    expected = fit.case_embd.detach().clone()
    fit.initialize_task_embedding("Default")
    torch.testing.assert_close(fit.case_embd, expected)


def test_shared_mlp_has_exactly_two_nonlinear_layers():
    fit = fitting()
    first, second = fit.task_layer1, fit.task_layer2
    assert not first.resnet and not second.resnet
    assert first.activation_function == second.activation_function == "tanh"
    expected = torch.tanh(
        torch.tanh(fit.case_embd @ first.w + first.b) @ second.w + second.b
    )
    torch.testing.assert_close(fit.get_case_embedding(), expected)
    assert not torch.allclose(expected, fit.case_embd)


@pytest.mark.parametrize("cls", [NativeFitting, PTFitting, SeZMEnergyFittingNet])
def test_typed_one_hot_matches_existing_interface(cls):
    kwargs = {
        "ntypes": 2,
        "dim_descrpt": 4,
        "neuron": [8],
        "seed": 43,
        "precision": "float64",
    }
    typed = cls(**kwargs, task_embedding={"type": "one-hot", "dim": 2})
    legacy = cls(**kwargs, dim_case_embd=2)
    np.testing.assert_array_equal(
        typed.case_embd
        if cls is NativeFitting
        else typed.case_embd.detach().cpu().numpy(),
        [1, 0],
    )
    typed.set_case_embd(1)
    legacy.set_case_embd(1)
    x, atype = inputs()
    if cls is NativeFitting:
        x, atype = x.cpu().numpy(), atype.cpu().numpy()
        np.testing.assert_array_equal(
            typed(x, atype)["energy"], legacy(x, atype)["energy"]
        )
    else:
        typed, legacy = typed.to(DEVICE), legacy.to(DEVICE)
        torch.testing.assert_close(
            typed(x, atype)["energy"], legacy(x, atype)["energy"], rtol=0, atol=0
        )
    assert typed.serialize()["@version"] == legacy.serialize()["@version"] == 5


def test_serialization_uses_one_feature_version_and_keeps_legacy_reader():
    fit = fitting()
    record = fit.serialize()
    assert record["@version"] == 6
    assert len(record["task_layers"]) == 2
    with pytest.raises(ValueError, match="not compatible"):
        NativeFitting.deserialize({**record, "@version": 7})
    legacy = NativeFitting(2, 4, neuron=[8], seed=43)
    record = legacy.serialize()
    assert record["@version"] == 5
    record.pop("@version")
    NativeFitting.deserialize(record)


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


def test_extension_preserves_heads_and_sharing_without_a_capacity():
    heads = {key: fitting(key) for key in ["B", "A"]}
    heads["B"].share_params(heads["A"], shared_level=0, resume=True)
    assert heads["B"].task_layer1 is heads["A"].task_layer1
    assert heads["B"].task_layer2 is heads["A"].task_layer2
    x, atype = inputs()
    before = {k: m(x, atype)["energy"].detach().clone() for k, m in heads.items()}
    shape = next(heads["A"].nets.parameters()).shape
    for key, parent in [("AA", "A"), ("C", "B")]:
        heads[key] = SeZMEnergyFittingNet.deserialize(heads[parent].serialize()).to(
            DEVICE
        )
        heads[key].share_params(heads["A"], shared_level=0, resume=True)
    assert len({m.case_embd.data_ptr() for m in heads.values()}) == 4
    assert all(next(m.nets.parameters()).shape == shape for m in heads.values())
    assert all(m.task_layer1 is heads["A"].task_layer1 for m in heads.values())
    assert all(m.task_layer2 is heads["A"].task_layer2 for m in heads.values())
    for key in ["A", "B"]:
        torch.testing.assert_close(heads[key](x, atype)["energy"], before[key])
    torch.testing.assert_close(heads["AA"](x, atype)["energy"], before["A"])
    torch.testing.assert_close(heads["C"](x, atype)["energy"], before["B"])
    # Training new vectors alone must neither alias nor mutate old task state.
    for m in heads.values():
        for p in m.parameters():
            if p is not m.case_embd:
                p.requires_grad_(False)
    opt = torch.optim.Adam([heads["AA"].case_embd, heads["C"].case_embd], lr=1e-3)
    for _ in range(3):
        opt.zero_grad()
        sum(heads[k](x, atype)["energy"].square().sum() for k in ["AA", "C"]).backward()
        opt.step()
    for key in ["A", "B"]:
        torch.testing.assert_close(heads[key](x, atype)["energy"], before[key])
    # Task initialization does not depend on how many other heads were created.
    torch.testing.assert_close(fitting("A").case_embd, fitting("A").case_embd)
    assert not torch.equal(fitting("A").case_embd, fitting("B").case_embd)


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


def test_rejects_incompatible_modes_and_backend():
    for kwargs in [{"dim_case_embd": 2}, {"case_film_embd": True}, {"moe": {}}]:
        with pytest.raises(ValueError, match="cannot be combined"):
            fitting(**kwargs)
    config = {
        "model": {"fitting_net": {"task_embedding": {"type": "embedding", "dim": 3}}}
    }
    validate_task_embedding_configuration(copy.deepcopy(config), "pt_expt")
    with pytest.raises(ValueError, match="only by the pt_expt"):
        validate_task_embedding_configuration(config, "pt")
