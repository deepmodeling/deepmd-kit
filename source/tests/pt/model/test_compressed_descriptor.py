# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor values and coordinate gradients across PT tabulation."""

from copy import (
    deepcopy,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.pt.model.descriptor import (
    BaseDescriptor,
    DescrptDPA1,
    DescrptDPA2,
    DescrptSeA,
    DescrptSeR,
    DescrptSeT,
)
from deepmd.pt.utils.env import (
    DEVICE,
    GLOBAL_PT_FLOAT_PRECISION,
)
from deepmd.pt.utils.nlist import (
    extend_input_and_build_neighbor_list,
)

from ...common.model_compression import (
    ATYPE,
    BOX,
    COORD,
)


def _evaluate(
    descriptor: BaseDescriptor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    coord = torch.tensor(
        COORD[None],
        dtype=GLOBAL_PT_FLOAT_PRECISION,
        device=DEVICE,
        requires_grad=True,
    )
    atype = torch.tensor([ATYPE], dtype=torch.int32, device=DEVICE)
    box = torch.tensor(BOX[None], dtype=coord.dtype, device=DEVICE)
    extended, types, mapping, nlist = extend_input_and_build_neighbor_list(
        coord,
        atype,
        descriptor.get_rcut(),
        descriptor.get_sel(),
        mixed_types=descriptor.mixed_types(),
        box=box,
    )
    output = descriptor(extended, types, nlist, mapping=mapping)[0]
    weights = [p for p in descriptor.parameters() if p.requires_grad]
    grad, *weight_grads = torch.autograd.grad(
        output.sum(), (coord, *weights), allow_unused=True
    )
    assert grad is not None
    return output, grad, sum(g is not None for g in weight_grads)


def _check_compression(descriptor: BaseDescriptor, precision: str) -> None:
    reference, reference_grad, active = _evaluate(descriptor)
    tabulated = deepcopy(descriptor)
    tabulated.enable_compression(0.5)
    compressed, compressed_grad, active_compressed = _evaluate(tabulated)
    # Tabulation replaces evaluations of trainable embedding networks with
    # lookups, so fewer weights contribute to the descriptor's gradient.
    assert active_compressed < active
    tol = 1e-5 if precision == "float32" else 1e-10
    grad_tol = 1e-4 if precision == "float32" else 1e-9
    torch.testing.assert_close(compressed, reference, atol=tol, rtol=tol)
    torch.testing.assert_close(
        compressed_grad, reference_grad, atol=grad_tol, rtol=grad_tol
    )


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize(
    ("descriptor", "options"),
    [
        pytest.param(DescrptSeA, {"axis_neuron": 3, "type_one_side": True}, id="se_a"),
        pytest.param(
            DescrptSeA, {"axis_neuron": 3, "type_one_side": False}, id="se_a-two-side"
        ),
        pytest.param(DescrptSeR, {}, id="se_r"),
        pytest.param(DescrptSeT, {}, id="se_t"),
    ],
)
def test_se(precision: str, descriptor: type[BaseDescriptor], options: dict) -> None:
    model = descriptor(
        6.0, 5.8, [9, 10], [6, 12, 24], seed=21, precision=precision, **options
    )
    _check_compression(model, precision)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("type_one_side", [True, False])
def test_dpa2(precision: str, type_one_side: bool) -> None:
    descriptor = DescrptDPA2(
        ntypes=2,
        repinit=RepinitArgs(
            rcut=6.0,
            rcut_smth=5.8,
            nsel=10,
            tebd_input_mode="strip",
            type_one_side=type_one_side,
        ),
        repformer=RepformerArgs(rcut=5.0, rcut_smth=4.8, nsel=9),
        precision=precision,
        seed=21,
    )
    _check_compression(descriptor, precision)


def _dpa1(
    precision: str,
    type_one_side: bool,
    lmax: int,
    exclude_types: list[tuple[int, int]],
) -> DescrptDPA1:
    return DescrptDPA1(
        rcut=6.0,
        rcut_smth=5.8,
        sel=[10],
        ntypes=2,
        neuron=[6, 12, 24],
        axis_neuron=3,
        tebd_dim=4,
        attn=8,
        attn_layer=0,
        seed=21,
        precision=precision,
        type_one_side=type_one_side,
        tebd_input_mode="strip",
        lmax=lmax,
        exclude_types=exclude_types,
    )


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("type_one_side", [True, False])
@pytest.mark.parametrize("lmax", [1, 2, 3, 4])
def test_dpa1(precision: str, type_one_side: bool, lmax: int) -> None:
    descriptor = _dpa1(precision, type_one_side, lmax, [])
    _check_compression(descriptor, precision)


def test_dpa1_excluded_type_holes() -> None:
    descriptor = _dpa1("float64", True, 2, [(0, 1)])
    _check_compression(descriptor, "float64")
