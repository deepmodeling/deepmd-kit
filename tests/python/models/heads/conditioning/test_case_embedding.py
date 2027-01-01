# SPDX-License-Identifier: LGPL-3.0-or-later
"""Folding the case embedding of a fitting into its first layer.

The case embedding is the same block of input columns for every atom, so the
fold moves its product with the first-layer weight into the bias. The folded
fitting carries no case embedding and gives the outputs of the original, also
after a serialization round trip. A first layer whose residual adds its input
to the output keeps the case embedding.
"""

import pytest
import torch

from deepmd.dpmodel.fitting.heads.dpa4_energy import (
    SeZMEnergyFittingNet,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.tensors.device import (
    default_device,
)

NF, NLOC, NTYPES, NCASE = 2, 5, 2, 3


def _fitting(
    dim_descrpt: int, mixed_types: bool, numb_fparam: int, numb_aparam: int
) -> InvarFitting:
    fitting = InvarFitting(
        "energy",
        NTYPES,
        dim_descrpt,
        1,
        neuron=[16, 16],
        resnet_dt=True,
        numb_fparam=numb_fparam,
        numb_aparam=numb_aparam,
        dim_case_embd=NCASE,
        mixed_types=mixed_types,
        seed=3,
    )
    fitting.set_case_embd(1)
    return fitting.to(default_device())


@pytest.mark.parametrize(
    ("dim_descrpt", "mixed_types", "numb_fparam", "numb_aparam"),
    [
        (12, True, 0, 0),  # one network over the descriptor and the case
        (12, False, 2, 3),  # per-type networks behind frame and atomic parameters
        (16, True, 0, 0),  # the first layer turns square once folded
    ],
)
def test_the_folded_fitting_gives_the_outputs_of_the_original(
    dim_descrpt: int, mixed_types: bool, numb_fparam: int, numb_aparam: int
) -> None:
    rng = torch.Generator(device=default_device()).manual_seed(0)
    fitting = _fitting(dim_descrpt, mixed_types, numb_fparam, numb_aparam)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, generator=rng, device=default_device(), dtype=torch.float64
        )

    descriptor = sample(NF, NLOC, dim_descrpt)
    atype = torch.randint(NTYPES, (NF, NLOC), generator=rng, device=default_device())
    fparam = sample(NF, numb_fparam) if numb_fparam else None
    aparam = sample(NF, NLOC, numb_aparam) if numb_aparam else None
    expected = fitting(descriptor, atype, fparam=fparam, aparam=aparam)["energy"]

    fitting.fold_case_embedding()

    assert fitting.dim_case_embd == 0
    assert fitting.case_embd is None
    assert fitting.nets[0].in_dim == dim_descrpt + numb_fparam + numb_aparam
    restored = InvarFitting.deserialize(fitting.serialize()).to(default_device())
    for folded in (fitting, restored):
        torch.testing.assert_close(
            folded(descriptor, atype, fparam=fparam, aparam=aparam)["energy"],
            expected,
            rtol=0.0,
            atol=1e-12,
        )


@pytest.mark.parametrize(
    "dim_input",
    [16, 8],  # the residual adds the input once, or twice side by side
)
def test_a_residual_over_the_case_columns_keeps_the_case_embedding(
    dim_input: int,
) -> None:
    # The descriptor and the case together are as wide as the first layer, or
    # half as wide, so its residual adds the case embedding to the output.
    fitting = _fitting(dim_input - NCASE, True, 0, 0)

    fitting.fold_case_embedding()

    assert fitting.dim_case_embd == NCASE
    assert fitting.nets[0][0].w.shape == (dim_input, 16)


@pytest.mark.parametrize("gated", [False, True])
def test_bias_free_linear_case_fold(gated: bool) -> None:
    """A constant case supplies the sole bias of a linear readout."""
    options = {
        "neuron": [],
        "bias_out": False,
        "dim_case_embd": NCASE,
        "precision": "bfloat16",
        "seed": 3,
    }
    fitting = (
        SeZMEnergyFittingNet(NTYPES, 4, **options)
        if gated
        else InvarFitting("energy", NTYPES, 4, 1, **options)
    )
    fitting.set_case_embd(1)
    fitting.to(default_device())
    descriptor = torch.zeros((1, 2, 4), device=default_device(), dtype=torch.float64)
    atype = torch.tensor([[0, 1]], device=default_device())
    expected = fitting(descriptor, atype)["energy"]
    fitting.fold_case_embedding()
    for model in (
        fitting,
        type(fitting).deserialize(fitting.serialize()).to(default_device()),
    ):
        net = model.nets[0]
        assert net.bias_out
        layer = net.output_layer if gated else net[-1]
        assert layer.b.dtype == layer.w.dtype
        torch.testing.assert_close(
            model(descriptor, atype)["energy"], expected, rtol=0, atol=0
        )


def test_case_modulation_preserves_descriptor_gradients() -> None:
    """Check the directional derivative with nonzero case modulation."""
    fitting = SeZMEnergyFittingNet(
        1, 3, [5], dim_case_embd=2, case_film_embd=True, precision="float64", seed=7
    ).to(default_device())
    fitting.set_case_embd(1)
    rng = torch.Generator(device=default_device()).manual_seed(12)
    with torch.no_grad():
        for weight in fitting.nets[0].case_film.projectors:
            weight.normal_(generator=rng)
    x = torch.randn(
        1, 2, 3, generator=rng, device=default_device(), dtype=torch.float64
    )
    types = torch.zeros((1, 2), dtype=torch.long, device=default_device())
    x.requires_grad_()
    energy = fitting(x, types)["energy"]
    (gradient,) = torch.autograd.grad(energy.sum(), x)
    direction = torch.randn(
        x.shape, generator=rng, device=default_device(), dtype=x.dtype
    )
    step = 1e-5
    plus = fitting(x + step * direction, types)["energy"]
    minus = fitting(x - step * direction, types)["energy"]
    torch.testing.assert_close(
        (gradient * direction).sum(),
        (plus - minus).sum() / (2 * step),
        rtol=1e-7,
        atol=0,
    )
