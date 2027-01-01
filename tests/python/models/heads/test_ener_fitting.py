# SPDX-License-Identifier: LGPL-3.0-or-later
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.dpmodel.fitting.ener_fitting import EnergyFittingNet as EnergyFittingNetDP
from deepmd.execution.heads import (
    EnergyFittingNet,
    ener_fitting,
)
from deepmd.execution.kernels.fitting.graph import (
    op_available,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.cxx_op import (
    ENABLE_CUSTOMIZED_OP,
)


def test_element_reference_applies_only_to_its_network() -> None:
    """A reference outside the type map leaves the single element unchanged."""
    fitting = EnergyFittingNet(
        ntypes=1, dim_descrpt=4, neuron=[4], mixed_types=False, seed=7
    ).to(env.DEVICE)
    record = fitting.serialize()
    record["atom_ener"] = [None, 2.5]
    restored = EnergyFittingNet.deserialize(record).to(env.DEVICE)
    descriptor = torch.zeros(1, 4, device=env.DEVICE)
    atype = torch.zeros(1, dtype=torch.int64, device=env.DEVICE)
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
        .to(env.DEVICE)
        .eval()
    )
    descriptor = torch.zeros(2, 12, dtype=torch.float32, device=env.DEVICE)
    atype = torch.tensor([0, 1], device=env.DEVICE)
    plain = EnergyFittingNet.deserialize(
        {**fitting.serialize(), "atom_ener": [None] * 3}
    ).to(env.DEVICE)
    assert torch.all(plain.call_graph(descriptor, atype)["energy"] != 0)
    for types, values in (
        (["H", "B", "O"], [0.0, None, None]),
        (["B", "O"], [None, None]),
    ):
        fitting.change_type_map(types)
        data = fitting.serialize()
        assert data["atom_ener"] == values
        restored = EnergyFittingNet.deserialize(data).to(env.DEVICE).eval()
        for model in (fitting, restored):
            energy = model.call_graph(descriptor, atype)["energy"]
            torch.testing.assert_close(energy, torch.zeros_like(energy))


@pytest.mark.skipif(
    not ENABLE_CUSTOMIZED_OP or not op_available(),
    reason="the fused fitting operator is unavailable",
)
@pytest.mark.parametrize("activation", ["tanh", "silu"])  # activation_function
@pytest.mark.parametrize(
    "reference_mode", ["none", "vacuum", "folded"]
)  # vacuum reference: none / passed per call / folded into the bias
def test_fused_fitting_matches_portable(
    monkeypatch: pytest.MonkeyPatch, activation: str, reference_mode: str
) -> None:
    """The fused readout and its gradient match the portable one across vacuum folding."""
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
        .to(env.DEVICE)
        .eval()
    )
    generator = torch.Generator(device=env.DEVICE).manual_seed(5)
    descriptor = torch.randn(
        8, 12, generator=generator, dtype=torch.float32, device=env.DEVICE
    ).requires_grad_(True)
    atype = torch.arange(8, dtype=torch.int64, device=env.DEVICE) % 2
    vacuum = (
        torch.randn(2, 12, generator=generator, dtype=torch.float32, device=env.DEVICE)
        if reference_mode != "none"
        else None
    )
    with torch.no_grad():
        fitting.bias_atom_e[:, 0].copy_(fitting.bias_atom_e.new_tensor([1.25, -0.75]))
    if reference_mode == "folded":
        fitting.fold_vacuum_reference(vacuum)
        vacuum = None

    kwargs = {"vacuum_descriptor": vacuum}
    reference = EnergyFittingNetDP.call_graph(
        fitting, descriptor, atype, return_middle_output=True, **kwargs
    )
    with mock.patch.object(
        ener_fitting, "graph_fitting", wraps=ener_fitting.graph_fitting
    ) as fused:
        actual = fitting.call_graph(descriptor, atype, **kwargs)["energy"]
        with_middle = fitting.call_graph(
            descriptor, atype, return_middle_output=True, **kwargs
        )
    fused.assert_called_once()
    torch.testing.assert_close(with_middle, reference)
    torch.testing.assert_close(actual, reference["energy"], atol=2e-5, rtol=2e-5)

    cotangent = torch.linspace(-1.0, 1.0, 8, device=env.DEVICE)[:, None]
    expected_gradient = torch.autograd.grad(
        (reference["energy"] * cotangent).sum(), descriptor
    )
    actual_gradient = torch.autograd.grad((actual * cotangent).sum(), descriptor)
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=2e-5, rtol=2e-5)
    assert actual_gradient[0].abs().max() > 1e-6
