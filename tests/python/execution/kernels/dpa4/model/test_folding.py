# SPDX-License-Identifier: LGPL-3.0-or-later
"""Grid-branch FFN folding for DPA4 inference."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4.network.ffn import (
    EquivariantFFN,
)
from deepmd.execution.kernels.dpa4.selection import (
    prepare_cuda_freeze,
    select_functions,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.cluster import (
    descriptor_cluster,
)
from tests.cases.model_inputs.dpa4 import (
    jitter_zero_arrays,
    preset_descriptor_options,
)
from tests.support.execution.dpa4_kernels import (
    disable_kernel_levels,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

# Representative (SO(3) grid, kmax, branches, bias, parity, lmax) layouts
# covering both S2 (kmax=0) and SO(3) (kmax=0/1) branch folding.
FFN_LAYOUTS = [
    (True, 0, 1, False, False, 1),
    (True, 0, 2, True, True, 2),
    (True, 1, 1, True, False, 2),
    (True, 1, 2, False, True, 2),
    (False, 0, 1, False, True, 1),
    (False, 0, 2, True, False, 2),
]


def _ffn_data(layout: tuple, seed: int) -> dict:
    so3_grid, kmax, branches, bias, parity, lmax = layout
    ffn = EquivariantFFN(
        lmax=lmax,
        parity=parity,
        channels=8,
        hidden_channels=6,
        kmax=kmax,
        grid_branch=branches,
        ffn_so3_grid=so3_grid,
        s2_activation=not so3_grid,
        mlp_bias=bias,
        precision="float64",
        seed=seed,
    )
    data = ffn.serialize()
    rng = np.random.default_rng(seed)
    for key, value in data["@variables"].items():
        if isinstance(value, np.ndarray) and value.dtype.kind == "f":
            noise = rng.normal(0.0, 0.4, value.shape)
            data["@variables"][key] = noise.astype(value.dtype)
    return data


def _features(seed: int, shape: tuple[int, ...]) -> torch.Tensor:
    values = np.random.default_rng(seed).normal(size=shape)
    return torch.tensor(values, device=default_device(), requires_grad=True)


def _outputs(
    out: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Output, input gradient and Hessian-vector product of the same objective."""
    gradient = torch.autograd.grad((out**2).sum(), x, create_graph=True)[0]
    direction = torch.linspace(-1, 1, x.numel(), dtype=x.dtype, device=x.device)
    second = torch.autograd.grad(gradient, x, grad_outputs=direction.reshape_as(x))[0]
    return out.detach(), gradient.detach(), second


@pytest.mark.parametrize("layout", FFN_LAYOUTS)
def test_projected_branch_fold(layout: tuple) -> None:
    """Use common weights for full and scalar readouts and their first two derivatives."""
    data = _ffn_data(layout, seed=sum(layout) + 7)
    reference = EquivariantFFN.deserialize(data).eval()
    folded = EquivariantFFN.deserialize(data).eval()
    hidden = folded.hidden_channels
    # Non-identity projections and an active gate distinguish reading a scalar
    # pair before the projection from reading the projected operands.
    left = folded.act.grid_op.left_proj.weight[:, :hidden]
    identity = torch.eye(hidden, dtype=left.dtype, device=left.device)
    assert (left - identity).abs().max() > 0.1
    assert folded.act.scalar_gate.weight.abs().max() > 0.1

    x = _features(3, (5, (layout[-1] + 1) ** 2, 1, 8))
    folded.prepare_inference_weights()
    assert folded._folded_weight is not None
    full = reference(x)
    scalar = reference.call_scalar(x)
    torch.testing.assert_close(scalar, full[:, :1], rtol=1e-11, atol=1e-12)
    for actual, expected in ((folded(x), full), (folded.call_scalar(x), scalar)):
        for got, want in zip(_outputs(actual, x), _outputs(expected, x), strict=True):
            assert want.abs().max() > 1e-3
            torch.testing.assert_close(got, want, rtol=1e-11, atol=1e-12)


def test_fold_is_evaluation_only() -> None:
    layout = (True, 0, 1, True, True, 2)
    data = _ffn_data(layout, seed=23)
    ffn = EquivariantFFN.deserialize(data)
    state_before = deepcopy(ffn.state_dict())
    serialized_before = deepcopy(ffn.serialize())

    with pytest.raises(RuntimeError, match="evaluation mode"):
        ffn.prepare_inference_weights()
    ffn.eval().prepare_inference_weights()
    # Non-persistent snapshots: neither the state dict nor the record changes.
    torch.testing.assert_close(ffn.state_dict(), state_before, rtol=0, atol=0)
    serialized_after = ffn.serialize()
    np.testing.assert_equal(serialized_after, serialized_before)
    assert "grid_branch_proj" not in serialized_after["config"]
    assert "grid_bound" not in serialized_after["config"]

    # Training keeps the full branch with live projection gradients.
    ffn.train()
    assert ffn._folded_weight is None
    reference = EquivariantFFN.deserialize(data)
    x = _features(4, (5, 9, 1, 8)).detach()
    out = ffn(x)
    torch.testing.assert_close(out, reference(x), rtol=0, atol=0)
    out.square().sum().backward()
    assert ffn.act.grid_op.left_proj.weight.grad.abs().max() > 0
    assert ffn.act.grid_op.right_proj.weight.grad.abs().max() > 0

    # Both serialized parameters and training checkpoints replace the live maps.
    ffn.eval().prepare_inference_weights()
    ffn._load_variables(serialized_before["@variables"])
    assert ffn._folded_weight is None

    ffn.prepare_inference_weights()
    replacement = EquivariantFFN.deserialize(_ffn_data(layout, seed=29)).eval()
    ffn.load_state_dict(replacement.state_dict())
    torch.testing.assert_close(ffn(x), replacement(x), rtol=0, atol=0)


_Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
_Result = tuple[torch.Tensor, torch.Tensor]


def _descriptor_options(precision: str, nsel: int, rcut: float) -> dict:
    return preset_descriptor_options(
        "dpa4.5-nano-v20261111",
        ntypes=2,
        sel=[nsel],
        rcut=rcut,
        precision=precision,
        seed=29,
    )


def _branch_ffns(descriptor: DescrptDPA4) -> list:
    return [
        module
        for module in descriptor.modules()
        if isinstance(module, EquivariantFFN) and module.use_grid_branch
    ]


def _descriptor_inputs(
    inputs: tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    dtype: torch.dtype,
) -> _Inputs:
    coord, atype, nlist = inputs
    return (
        torch.tensor(coord, dtype=dtype, device=device, requires_grad=True),
        torch.tensor(atype, dtype=torch.int64, device=device),
        torch.tensor(nlist, dtype=torch.int64, device=device),
    )


def _descriptor_and_gradient(descriptor: Callable, inputs: _Inputs) -> _Result:
    output = descriptor(*inputs)[0]
    gradient = torch.autograd.grad(output.square().sum(), inputs[0])[0]
    return output.detach(), gradient.detach()


def _branch_fold_results(
    data: dict, inputs: _Inputs
) -> tuple[Callable, _Result, _Result]:
    device = inputs[0].device
    reference = DescrptDPA4.deserialize(data).to(device).eval()
    folded = DescrptDPA4.deserialize(data).to(device).eval()
    ffns = _branch_ffns(folded)
    assert ffns and len(ffns) == len(folded.blocks)
    for ffn in ffns:
        ffn.prepare_inference_weights()
        assert ffn._folded_weight is not None
    expected = _descriptor_and_gradient(reference, inputs)
    functions = select_functions(folded, device=device, deployment=True)
    evaluate = partial(folded, functions=functions)
    actual = _descriptor_and_gradient(evaluate, inputs)
    return evaluate, expected, actual


def test_descriptor_fold_float64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Grid folding preserves the full descriptor and its coordinate derivative."""
    disable_kernel_levels(monkeypatch)
    nsel, rcut = 12, 4.0
    data = jitter_zero_arrays(
        DescrptDPA4(**_descriptor_options("float64", nsel, rcut)).serialize(),
        np.random.default_rng(37),
    )
    inputs = _descriptor_inputs(
        descriptor_cluster(41, 10, nsel, rcut), torch.device("cpu"), torch.float64
    )
    _, expected, actual = _branch_fold_results(data, inputs)
    assert expected[1].abs().max() > 1e-6
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)


def test_prepare_cuda_freeze_folds_every_branch_ffn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The freeze preparation of the descriptor applies the fold."""
    disable_kernel_levels(monkeypatch)
    # The export prepares a CPU copy before tracing.
    descriptor = DescrptDPA4(**_descriptor_options("float32", 12, 4.0))
    prepare_cuda_freeze(descriptor.to("cpu").eval())
    ffns = _branch_ffns(descriptor)
    assert ffns
    assert all(ffn._folded_weight is not None for ffn in ffns)


@pytest.mark.cuda_ci
@pytest.mark.skipif(
    not is_nvidia(default_device()) or not torch.cuda.is_available(),
    reason="requires an NVIDIA GPU",
)
def test_descriptor_fold_on_the_inference_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The folded float32 descriptor under the default inference kernels.

    A symbolic trace, as the export records it, reproduces the eager output.
    """
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    disable_kernel_levels(monkeypatch)
    monkeypatch.setenv("DP_TRITON_INFER", "2")
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    nsel, rcut = 24, 4.0
    data = jitter_zero_arrays(
        DescrptDPA4(**_descriptor_options("float32", nsel, rcut)).serialize(),
        np.random.default_rng(43),
    )
    inputs = _descriptor_inputs(
        descriptor_cluster(47, 24, nsel, rcut), default_device(), torch.float32
    )
    folded, expected, actual = _branch_fold_results(data, inputs)
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-4, atol=1e-4)

    coord, atype, nlist = inputs
    coord = coord.detach()
    traced = make_fx(
        lambda c, a, n: folded(c, a, n)[0],
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
    )(coord, atype, nlist)
    assert any(
        node.target is torch.ops.deepmd.dpa4_grid_pair.default
        for node in traced.graph.nodes
    )
    torch.testing.assert_close(
        traced(coord, atype, nlist), actual[0], rtol=1e-5, atol=1e-6
    )
