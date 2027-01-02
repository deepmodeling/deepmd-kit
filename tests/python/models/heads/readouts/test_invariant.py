# SPDX-License-Identifier: LGPL-3.0-or-later
"""Type selection and batched export for invariant fitting."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.models.assembly.construction.component_export import (
    export_save_load_and_compare,
)
from tests.python.models.heads.readouts.features import (
    DIM_DESCRPT,
    fitting_inputs,
)


@pytest.mark.parametrize(
    ("mixed", "width", "nfp", "nap", "excluded"),
    [
        (True, 1, 0, 0, []),
        (True, 2, 0, 0, [1]),
        (False, 2, 3, 0, [0]),
        (True, 1, 0, 4, [0]),
        (False, 1, 3, 4, [1]),
        (True, 2, 3, 4, []),
    ],
)
def test_type_selection(
    mixed: bool, width: int, nfp: int, nap: int, excluded: list[int]
) -> None:
    fitting = InvarFitting(
        "energy",
        2,
        DIM_DESCRPT,
        width,
        neuron=[6, 6],
        mixed_types=mixed,
        exclude_types=excluded,
        numb_fparam=nfp,
        numb_aparam=nap,
        seed=GLOBAL_SEED,
    ).to(default_device())
    restored = InvarFitting.deserialize(fitting.serialize()).to(default_device())
    assert set(restored.get_sel_type()) == {0, 1} - set(excluded)
    descriptor, atype = (
        torch.as_tensor(x, device=default_device()) for x in fitting_inputs()
    )
    nf, nloc = atype.shape
    rng = torch.Generator(device=default_device()).manual_seed(GLOBAL_SEED)
    params = {
        "fparam": torch.randn(
            nf, nfp, dtype=descriptor.dtype, generator=rng, device=default_device()
        )
        if nfp
        else None,
        "aparam": torch.randn(
            nf,
            nloc,
            nap,
            dtype=descriptor.dtype,
            generator=rng,
            device=default_device(),
        )
        if nap
        else None,
    }
    actual = restored(descriptor, atype, **params)["energy"]
    assert actual.shape == (*atype.shape, width)
    torch.testing.assert_close(
        actual, fitting(descriptor, atype, **params)["energy"], rtol=1e-7, atol=0
    )
    masked = torch.isin(atype, atype.new_tensor(excluded))
    assert not actual[masked].count_nonzero()
    assert actual[~masked].count_nonzero()


def test_input_configuration() -> None:
    for options, field in (
        ({"neuron": [4, 0, 4]}, "neuron"),
        ({"default_fparam": [1.0]}, "default_fparam"),
        ({"numb_fparam": 1, "default_fparam": [[1.0]]}, "default_fparam"),
        ({"numb_fparam": 2, "default_fparam": [1.0, np.bool_(False)]}, "real"),
        ({"numb_fparam": 1, "default_fparam": [np.complex64(1j)]}, "real"),
        ({"numb_fparam": 1, "default_fparam": [1e7]}, "finite in float16"),
        ({"bias_atom": np.zeros((2, 2))}, "bias_atom_e"),
    ):
        with pytest.raises(ValueError, match=field):
            InvarFitting("energy", 2, 5, 1, precision="float16", **options)
    linear = InvarFitting("energy", 2, 5, 1, neuron=[], default_fparam=[])
    assert linear.get_default_fparam() == []


def test_input_dimensions() -> None:
    fitting = InvarFitting(
        "energy", 2, 5, 1, numb_fparam=3, numb_aparam=4, seed=GLOBAL_SEED
    ).to(default_device())
    atype = torch.tensor([[0, 1]], device=default_device())
    descriptor = torch.ones(
        (*atype.shape, 5), device=default_device(), dtype=torch.float64
    )
    fparam = descriptor.new_ones((1, 3))
    aparam = descriptor.new_ones((*atype.shape, 4))
    with pytest.raises(ValueError, match="Expected descriptor width 5, got 4"):
        fitting(descriptor[..., :-1], atype, fparam=fparam, aparam=aparam)
    with pytest.raises(ValueError, match="input fparam"):
        fitting(descriptor, atype, fparam=fparam[..., :-1], aparam=aparam)
    with pytest.raises(ValueError, match="input aparam"):
        fitting(descriptor, atype, fparam=fparam, aparam=aparam[..., :-1])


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
        .to(default_device())
        .eval()
    )
    generator = torch.Generator(device=default_device()).manual_seed(GLOBAL_SEED)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, generator=generator, dtype=torch.float64, device=default_device()
        )

    features, types = fitting_inputs()
    descriptor = torch.as_tensor(features, device=default_device())
    atype = torch.as_tensor(types, device=default_device())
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
    ).to(default_device())
    with torch.no_grad():
        for index, scale in enumerate((0.001, 200.0, 300.0)):
            net = fitting.nets[index]
            net[0].w.fill_(scale)
            net[0].b.zero_()
            net[1].w.fill_(0.5)
            net[1].b.zero_()
    types = torch.tensor([0, 1], device=default_device())
    x = torch.tensor(
        [[1000.0], [0.01]],
        dtype=torch.float16,
        device=default_device(),
        requires_grad=True,
    )
    vacuum = (x.detach() / 2).reshape(2, 1, 1).requires_grad_(True)
    features = {}
    result = fitting.call_graph(
        x, types, vacuum_descriptor=vacuum, feature_outputs=features
    )
    expected = []
    for index in range(2):
        net = fitting.nets[index]
        hidden = net.call_until_last(x[index])
        torch.testing.assert_close(
            features["atomic_feature"][index], hidden.to(features["atomic_feature"])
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
