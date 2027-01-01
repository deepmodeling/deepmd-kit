# SPDX-License-Identifier: LGPL-3.0-or-later
"""Type selection and batched export for invariant fitting."""

import pytest
import torch

from deepmd.execution.heads import (
    InvarFitting,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from ....cases.models.fitting import (
    DIM_DESCRPT,
    fitting_inputs,
)
from ....cases.seed import (
    GLOBAL_SEED,
)
from ...export.export_helpers import (
    export_save_load_and_compare,
)


@pytest.mark.parametrize(("mixed_types", "excluded"), [(True, 1), (False, 0)])
def test_type_selection(mixed_types: bool, excluded: int) -> None:
    fitting = InvarFitting(
        "energy",
        2,
        DIM_DESCRPT,
        2,
        mixed_types=mixed_types,
        exclude_types=[excluded],
        seed=GLOBAL_SEED,
    ).to(DEVICE)
    restored = InvarFitting.deserialize(fitting.serialize()).to(DEVICE)
    assert set(restored.get_sel_type()) == {0, 1} - {excluded}
    descriptor, atype = (torch.as_tensor(x, device=DEVICE) for x in fitting_inputs())
    actual = restored(descriptor, atype)["energy"]
    torch.testing.assert_close(
        actual, fitting(descriptor, atype)["energy"], rtol=1e-7, atol=0
    )
    assert torch.count_nonzero(actual[atype == excluded]) == 0
    assert torch.count_nonzero(actual[atype != excluded]) > 0


@pytest.mark.parametrize("mixed_types", [True, False])
def test_export_gradient(mixed_types: bool) -> None:
    fitting = (
        InvarFitting(
            "energy",
            2,
            DIM_DESCRPT,
            1,
            numb_fparam=3,
            numb_aparam=4,
            mixed_types=mixed_types,
            precision="float64",
            seed=GLOBAL_SEED,
        )
        .to(DEVICE)
        .eval()
    )
    generator = torch.Generator(device=DEVICE).manual_seed(GLOBAL_SEED)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, generator=generator, dtype=torch.float64, device=DEVICE
        )

    features, types = fitting_inputs()
    descriptor = torch.as_tensor(features, device=DEVICE)
    atype = torch.as_tensor(types, device=DEVICE)
    nf, nloc = atype.shape

    def evaluate(
        descriptor: torch.Tensor,
        atype: torch.Tensor,
        fparam: torch.Tensor,
        aparam: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        descriptor = descriptor.detach().requires_grad_(True)
        output = fitting(descriptor, atype, fparam=fparam, aparam=aparam)
        energy = output["energy"]
        return energy, torch.autograd.grad(energy.sum(), descriptor)[0]

    inputs = (descriptor, atype, sample(nf, 3), sample(nf, nloc, 4))
    nframes = torch.export.Dim("nframes", min=1)
    export_save_load_and_compare(
        evaluate,
        inputs,
        evaluate(*inputs),
        tuple({0: nframes} for _ in inputs),
        extra_inputs=tuple(x[:1] for x in inputs),
        rtol=1e-10,
        atol=1e-10,
    )


def test_element_networks_only_read_their_own_rows() -> None:
    """A large descriptor only fits in the range of its own FP16 network."""
    fitting = InvarFitting(
        "energy",
        3,
        1,
        1,
        neuron=[3],
        mixed_types=False,
        vacuum_ref=True,
        activation_function="silu",
        precision="float16",
        resnet_dt=False,
        seed=7,
    ).to(DEVICE)
    with torch.no_grad():
        for index, scale in enumerate((0.001, 200.0, 300.0)):
            net = fitting.nets[index]
            net[0].w.fill_(scale)
            net[0].b.zero_()
            net[1].w.fill_(0.5)
            net[1].b.zero_()
    types = torch.tensor([0, 1], device=DEVICE)
    x = torch.tensor(
        [[1000.0], [0.01]], dtype=torch.float16, device=DEVICE, requires_grad=True
    )
    vacuum = (x.detach() / 2).reshape(2, 1, 1).requires_grad_(True)
    result = fitting.call_graph(
        x, types, vacuum_descriptor=vacuum, return_middle_output=True
    )
    expected = []
    for index in range(2):
        net = fitting.nets[index]
        hidden = net.call_until_last(x[index])
        torch.testing.assert_close(
            result["middle_output"][index], hidden.to(result["middle_output"])
        )
        expected.append(net.call_last(hidden) - net(vacuum[index, 0]))
    energy = torch.stack(expected).to(result["energy"])
    torch.testing.assert_close(result["energy"], energy)
    inputs = (x, vacuum, *fitting.parameters())
    actual = torch.autograd.grad(result["energy"].sum(), inputs)
    reference = torch.autograd.grad(energy.sum(), inputs, allow_unused=True)
    for value, target in zip(actual, reference, strict=True):
        torch.testing.assert_close(
            value, torch.zeros_like(value) if target is None else target
        )
    empty = fitting.call_graph(x[:0], types[:0], vacuum_descriptor=vacuum[:0])
    assert empty["energy"].shape == (0, 1)
