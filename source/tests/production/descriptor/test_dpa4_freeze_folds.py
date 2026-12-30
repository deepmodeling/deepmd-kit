# SPDX-License-Identifier: LGPL-3.0-or-later
"""Grid-branch FFN folding and CSR sorting for DPA4 inference."""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import numpy as np
import pytest
import torch

try:
    import deepmd.execution.runtime.cxx_op  # noqa: F401
except ImportError:
    pass

from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
    EdgeCache,
)
from deepmd.dpmodel.descriptor.dpa4_nn.ffn import EquivariantFFN as EquivariantFFNDP
from deepmd.execution.runtime import (
    env,
)
from deepmd.model.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.model.descriptor.dpa4_nn import edge_cache as edge_cache_module
from deepmd.model.descriptor.dpa4_nn.ffn import (
    EquivariantFFN,
)

from ...dpa4_fixtures import (
    jitter_zero_arrays,
)
from .test_dpa4 import (
    descriptor_cluster,
    preset_descriptor_options,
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
    ffn = EquivariantFFNDP(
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


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _features(seed: int, shape: tuple[int, ...]) -> torch.Tensor:
    values = np.random.default_rng(seed).normal(size=shape)
    return torch.tensor(values, device=env.DEVICE, requires_grad=True)


def _outputs(
    ffn: torch.nn.Module, x: torch.Tensor, method: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Output, input gradient and Hessian-vector product of the same objective."""
    out = getattr(ffn, method)(x)
    gradient = torch.autograd.grad((out**2).sum(), x, create_graph=True)[0]
    direction = torch.linspace(-1, 1, x.numel(), dtype=x.dtype, device=x.device)
    second = torch.autograd.grad(gradient, x, grad_outputs=direction.reshape_as(x))[0]
    return out.detach(), gradient.detach(), second


@pytest.mark.parametrize("layout", FFN_LAYOUTS)
@pytest.mark.parametrize("method", ["call", "call_scalar"])
def test_fold_matches_the_projected_branch(layout: tuple, method: str) -> None:
    lmax = layout[-1]
    data = _ffn_data(layout, seed=sum(layout) + 7)
    reference = EquivariantFFN.deserialize(data).eval()
    folded = EquivariantFFN.deserialize(data).eval()
    grid_op = folded.act.grid_op
    hidden = folded.hidden_channels
    # The projections are far from the identity and the gate is live.
    left = _numpy(grid_op.left_proj.weight)[:, :hidden]
    assert np.abs(left - np.eye(hidden)).max() > 0.1
    assert np.abs(_numpy(folded.act.scalar_gate.weight)).max() > 0.1
    folded.prepare_inference_weights()
    assert folded._folded_weight is not None

    x = _features(3, (5, (lmax + 1) ** 2, 1, 8))
    for got, want in zip(
        _outputs(folded, x, method), _outputs(reference, x, method), strict=True
    ):
        assert want.abs().max() > 1e-3
        np.testing.assert_allclose(_numpy(got), _numpy(want), rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("layout", FFN_LAYOUTS)
def test_numpy_fold_matches(layout: tuple) -> None:
    lmax = layout[-1]
    ffn = EquivariantFFNDP.deserialize(_ffn_data(layout, seed=11))
    x = np.random.default_rng(5).normal(size=(4, (lmax + 1) ** 2, 1, 8))
    expected, expected_scalar = ffn.call(x), ffn.call_scalar(x)
    ffn.prepare_inference_weights()
    np.testing.assert_allclose(ffn.call(x), expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(
        ffn.call_scalar(x), expected_scalar, rtol=1e-11, atol=1e-12
    )


def test_projected_scalar_pair_would_differ() -> None:
    """The fold must read the unprojected pair: the projected one changes the output."""
    layout = (True, 1, 2, True, True, 2)
    ffn = EquivariantFFN.deserialize(_ffn_data(layout, seed=19)).eval()
    x = _features(2, (6, 9, 1, 8)).detach()
    expected = ffn(x)
    ffn.prepare_inference_weights()
    np.testing.assert_allclose(_numpy(ffn(x)), _numpy(expected), rtol=1e-11, atol=1e-12)

    # Read the scalar pair from the projected operands (first branch) instead.
    hidden = ffn.hidden_channels
    frame_zero = ffn.act.frame_zero_index
    # (L+1, C, 1, 2 * K * B * H) -> l = 0 rows, per operand and frame.
    scalar_rows = ffn._folded_weight[0, :, 0, :].reshape(8, 2, ffn.grid_n_frames, -1)
    wrong = scalar_rows[:, :, frame_zero, :hidden].reshape(8, 2 * hidden)
    ffn._folded_scalar_weight = wrong.contiguous()
    assert (ffn(x) - expected).abs().max() > 1e-3 * expected.abs().max()


def test_fold_is_evaluation_only() -> None:
    layout = (True, 0, 1, True, True, 2)
    data = _ffn_data(layout, seed=23)
    ffn = EquivariantFFN.deserialize(data)
    keys_before = dict(ffn.state_dict())
    serialized_before = ffn.serialize()

    with pytest.raises(RuntimeError, match="evaluation mode"):
        ffn.prepare_inference_weights()
    ffn.eval().prepare_inference_weights()
    # Non-persistent snapshots: neither the state dict nor the record changes.
    state = ffn.state_dict()
    assert state.keys() == keys_before.keys()
    for key, value in keys_before.items():
        torch.testing.assert_close(state[key], value, rtol=0, atol=0)
    serialized_after = ffn.serialize()
    assert serialized_after["config"] == serialized_before["config"]
    for key, value in serialized_before["@variables"].items():
        np.testing.assert_array_equal(serialized_after["@variables"][key], value)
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

    # Both portable records and training checkpoints replace the live maps.
    ffn.eval().prepare_inference_weights()
    ffn._load_variables(serialized_before["@variables"])
    assert ffn._folded_weight is None

    ffn.prepare_inference_weights()
    replacement = EquivariantFFN.deserialize(_ffn_data(layout, seed=29)).eval()
    ffn.load_state_dict(replacement.state_dict())
    torch.testing.assert_close(ffn(x), replacement(x), rtol=0, atol=0)


GATES = (
    "DP_TRITON_INFER",
    "DP_CUDA_INFER",
    "DP_CUTILE_INFER",
    "DP_CUTE_INFER",
    "DP_TRITON_TRAIN",
    "DP_CUDA_TRAIN",
)

_Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
_Result = tuple[torch.Tensor, torch.Tensor]


def _clear_fold_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in GATES:
        monkeypatch.setenv(name, "0")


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
        if isinstance(module, EquivariantFFNDP) and module.use_grid_branch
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


def _descriptor_and_gradient(descriptor: DescrptDPA4, inputs: _Inputs) -> _Result:
    output = descriptor(*inputs)[0]
    gradient = torch.autograd.grad(output.square().sum(), inputs[0])[0]
    return output.detach(), gradient.detach()


def _branch_fold_results(
    data: dict, inputs: _Inputs
) -> tuple[DescrptDPA4, _Result, _Result]:
    device = inputs[0].device
    reference = DescrptDPA4.deserialize(data).to(device).eval()
    folded = DescrptDPA4.deserialize(data).to(device).eval()
    ffns = _branch_ffns(folded)
    assert ffns and len(ffns) == len(folded.blocks)
    for ffn in ffns:
        ffn.prepare_inference_weights()
        assert ffn._folded_weight is not None
    expected = _descriptor_and_gradient(reference, inputs)
    actual = _descriptor_and_gradient(folded, inputs)
    return folded, expected, actual


def test_descriptor_fold_float64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Grid folding preserves the full descriptor and its coordinate derivative."""
    _clear_fold_gates(monkeypatch)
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
    _clear_fold_gates(monkeypatch)
    # The export prepares a CPU copy before tracing.
    descriptor = DescrptDPA4(**_descriptor_options("float32", 12, 4.0))
    descriptor.to("cpu").eval().prepare_cuda_freeze()
    ffns = _branch_ffns(descriptor)
    assert ffns
    assert all(ffn._folded_weight is not None for ffn in ffns)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_descriptor_fold_on_the_inference_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The folded float32 descriptor under the default inference kernels.

    A symbolic trace, as the export records it, reproduces the eager output.
    """
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    _clear_fold_gates(monkeypatch)
    monkeypatch.setenv("DP_TRITON_INFER", "2")
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    nsel, rcut = 24, 4.0
    data = jitter_zero_arrays(
        DescrptDPA4(**_descriptor_options("float32", nsel, rcut)).serialize(),
        np.random.default_rng(43),
    )
    inputs = _descriptor_inputs(
        descriptor_cluster(47, 24, nsel, rcut), torch.device("cuda"), torch.float32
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
    torch.testing.assert_close(
        traced(coord, atype, nlist), actual[0], rtol=1e-5, atol=1e-6
    )


def _edge_cache(key: torch.Tensor) -> EdgeCache:
    fields = dict.fromkeys(
        ("edge_type_feat", "edge_vec", "edge_len", "edge_rbf", "edge_env", "deg")
    )
    return EdgeCache(src=key, dst=key, inv_sqrt_deg=None, **fields)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is required"
            ),
        ),
    ],
)
def test_int32_csr_sort_equals_int64(device: str) -> None:
    n_node = 1000
    key = torch.randint(0, n_node, (50_000,), device=device)
    order, row_ptr = edge_cache_module.cached_edge_csr(_edge_cache(key), "dst", n_node)
    assert order.dtype == torch.int64 and row_ptr.dtype == torch.int64
    torch.testing.assert_close(
        order, torch.argsort(key, dim=0, stable=True), rtol=0, atol=0
    )
    counts = torch.bincount(key, minlength=n_node)
    torch.testing.assert_close(row_ptr[1:], torch.cumsum(counts, 0), rtol=0, atol=0)


def test_large_node_counts_keep_int64_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    sorted_dtypes = []
    argsort = torch.argsort

    def recording_argsort(key: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        sorted_dtypes.append(key.dtype)
        return argsort(key, *args, **kwargs)

    monkeypatch.setattr(torch, "argsort", recording_argsort)
    key = torch.tensor([5, 1, 3, 1, 0, 5])
    expected = argsort(key, dim=0, stable=True)
    for bound in (6, 5):
        monkeypatch.setattr(edge_cache_module, "_INT32_MAX", bound)
        order, _ = edge_cache_module.cached_edge_csr(_edge_cache(key), "src", 6)
        torch.testing.assert_close(order, expected, rtol=0, atol=0)
    assert sorted_dtypes == [torch.int32, torch.int64]
