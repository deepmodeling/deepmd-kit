# SPDX-License-Identifier: LGPL-3.0-or-later
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.execution.kernels.readout import fitting as graph
from deepmd.tensors.device import (
    default_device,
)


def test_element_reference_applies_only_to_its_network() -> None:
    """A reference outside the type map leaves the single element unchanged."""
    fitting = EnergyFittingNet(
        ntypes=1, dim_descrpt=4, neuron=[4], mixed_types=False, seed=7
    ).to(default_device())
    record = fitting.serialize()
    record["atom_ener"] = [None, 2.5]
    restored = EnergyFittingNet.deserialize(record).to(default_device())
    descriptor = torch.zeros(1, 4, device=default_device())
    atype = torch.zeros(1, dtype=torch.int64, device=default_device())
    torch.testing.assert_close(
        restored.call_graph(descriptor, atype), fitting.call_graph(descriptor, atype)
    )


def test_shared_reference_survives_type_remapping() -> None:
    """One reference enables subtraction on the entire mixed-type network."""
    fitting = (
        EnergyFittingNet(
            ntypes=3,
            type_map=["O", "H", "B"],
            atom_ener=[None, 0.0, None],
            dim_descrpt=12,
            neuron=[16, 16],
            resnet_dt=False,
            precision="float32",
            mixed_types=True,
            seed=3,
        )
        .to(default_device())
        .eval()
    )
    descriptor = torch.zeros(2, 12, dtype=torch.float32, device=default_device())
    atype = torch.tensor([0, 1], device=default_device())
    plain = EnergyFittingNet.deserialize(
        {**fitting.serialize(), "atom_ener": [None] * 3}
    ).to(default_device())
    assert torch.all(plain.call_graph(descriptor, atype)["energy"] != 0)
    for types, values in (
        (["H", "B", "O"], [0.0, None, None]),
        (["B", "O"], [None, None]),
    ):
        fitting.change_type_map(types)
        data = fitting.serialize()
        assert data["atom_ener"] == values
        restored = EnergyFittingNet.deserialize(data).to(default_device()).eval()
        for model in (fitting, restored):
            energy = model.call_graph(descriptor, atype)["energy"]
            torch.testing.assert_close(energy, torch.zeros_like(energy))


@pytest.mark.native_ci
@pytest.mark.skipif(
    not graph.op_available(),
    reason="the fused fitting operator is unavailable",
)
@pytest.mark.parametrize("activation", ["tanh", "silu"])  # activation_function
@pytest.mark.parametrize(
    "reference_mode", ["none", "vacuum", "folded"]
)  # vacuum reference: none / passed per call / folded into the bias
def test_fused_fitting_matches_tensor_layers(
    monkeypatch: pytest.MonkeyPatch, activation: str, reference_mode: str
) -> None:
    """The fused readout and its gradient match the tensor layers across vacuum folding."""
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    fitting = (
        EnergyFittingNet(
            ntypes=2,
            dim_descrpt=12,
            neuron=[16, 16],
            resnet_dt=False,
            activation_function=activation,
            precision="float32",
            mixed_types=True,
            vacuum_ref=reference_mode != "none",
            seed=3,
        )
        .to(default_device())
        .eval()
    )
    generator = torch.Generator(device=default_device()).manual_seed(5)
    descriptor = torch.randn(
        8, 12, generator=generator, dtype=torch.float32, device=default_device()
    ).requires_grad_(True)
    atype = torch.arange(8, dtype=torch.int64, device=default_device()) % 2
    vacuum = (
        torch.randn(
            2, 12, generator=generator, dtype=torch.float32, device=default_device()
        )
        if reference_mode != "none"
        else None
    )
    with torch.no_grad():
        fitting.bias_atom_e[:, 0].copy_(fitting.bias_atom_e.new_tensor([1.25, -0.75]))
    if reference_mode == "folded":
        fitting.fold_vacuum_reference(vacuum)
        vacuum = None

    kwargs = {"vacuum_descriptor": vacuum}
    with mock.patch.object(graph, "graph_fitting", wraps=graph.graph_fitting) as fused:
        actual = graph.evaluate_fitting(fitting, descriptor, atype, **kwargs)["energy"]
        fused.assert_called_once()
        features = {}
        reference = graph.evaluate_fitting(
            fitting, descriptor, atype, feature_outputs=features, **kwargs
        )
    fused.assert_called_once()
    hidden = fitting.nets[0].call_until_last(descriptor)
    torch.testing.assert_close(
        features["atomic_feature"], hidden.to(features["atomic_feature"])
    )
    torch.testing.assert_close(actual, reference["energy"], atol=2e-5, rtol=2e-5)

    cotangent = torch.linspace(-1.0, 1.0, 8, device=default_device())[:, None]
    expected_gradient = torch.autograd.grad(
        (reference["energy"] * cotangent).sum(), descriptor
    )
    actual_gradient = torch.autograd.grad((actual * cotangent).sum(), descriptor)
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=2e-5, rtol=2e-5)
    assert actual_gradient[0].abs().max() > 1e-6
