# SPDX-License-Identifier: LGPL-3.0-or-later
"""Edge environment matrix, switch and their coordinate pullbacks."""

from collections.abc import (
    Callable,
)

import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.neighbor.env_mat import (
    EnvMat,
)
from deepmd.dpmodel.neighbor.graph.env import edge_env_mat as edge_ref
from deepmd.execution.kernels.dispatch import (
    backend_device_type,
)
from deepmd.execution.kernels.environment.gpu.nv.env_mat import (
    TRITON_AVAILABLE,
    edge_env_mat,
    env_mat,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

requires_triton = pytest.mark.skipif(
    not is_nvidia(backend_device_type()) or not TRITON_AVAILABLE,
    reason="CUDA and Triton are required for the edge environment kernel",
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_triton)])
def test_protected_overlap_and_virtual_center(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """An empty virtual row and an overlapping real pair have finite pullbacks."""
    monkeypatch.setenv("DP_TRITON_INFER", "1")
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.25, 0.0, 0.0]]],
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    types = torch.tensor([[0, -1, 1, 1]], device=device)
    neighbors = torch.tensor([[[2, 3], [-1, -1]]], device=device)
    mean = torch.arange(16, device=device, dtype=coord.dtype).reshape(2, 2, 4)
    std = torch.full_like(mean, 2.0)
    reference = EnvMat(6.0, 1.0, 0.3).call(coord, types, neighbors, mean, std)
    observed = env_mat(
        coord, neighbors, types[:, :2], mean, std, 6.0, 1.0, protection=0.3
    )
    torch.testing.assert_close(observed, reference)
    (gradient,) = torch.autograd.grad(observed[0].sum(), coord)
    (expected,) = torch.autograd.grad(reference[0].sum(), coord)
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(gradient, expected)


@pytest.mark.parametrize(
    ("device_name", "dtype", "return_sw"),
    [
        ("cpu", torch.float32, True),
        pytest.param("cuda", torch.float32, False, marks=requires_triton),
        pytest.param("cuda", torch.float32, True, marks=requires_triton),
        pytest.param("cuda", torch.float64, True, marks=requires_triton),
    ],
)
def test_edge_values_and_gradient(
    device_name: str,
    dtype: torch.dtype,
    return_sw: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare environment and switch pullbacks on padded and masked edges."""
    monkeypatch.setenv("DP_TRITON_INFER", "1")
    device = torch.device(device_name)
    n_edge, ntypes = 4000, 3
    g = torch.Generator(device=device).manual_seed(0)
    edge_vec = torch.randn(n_edge, 3, generator=g, device=device, dtype=dtype) * 2.0
    edge_mask = torch.rand(n_edge, generator=g, device=device) > 0.2
    # Cover both zero-vector padding and masked edges retaining nonzero vectors.
    masked = torch.nonzero(~edge_mask, as_tuple=True)[0]
    edge_vec[masked[: masked.numel() // 2]] = 0.0
    center_type = torch.randint(0, ntypes, (n_edge,), generator=g, device=device)
    davg = torch.randn(ntypes, 4, generator=g, device=device, dtype=dtype)
    dstd = 0.5 + torch.rand(ntypes, 4, generator=g, device=device, dtype=dtype)
    g_env = torch.randn(n_edge, 4, generator=g, device=device, dtype=dtype)
    g_sw = torch.randn(n_edge, 1, generator=g, device=device, dtype=dtype)

    def evaluate(
        operator: Callable,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor | None]:
        edge = edge_vec.detach().requires_grad_()
        values = operator(
            edge,
            center_type,
            davg,
            dstd,
            6.0,
            2.0,
            edge_mask=edge_mask,
            return_sw=return_sw,
        )
        outputs = values if return_sw else (values,)
        if return_sw:
            assert outputs[1].shape == (n_edge, 1)
        cotangents = (g_env, g_sw) if return_sw else (g_env,)
        (gradient,) = torch.autograd.grad(
            outputs, edge, cotangents, retain_graph=return_sw
        )
        sw_gradient = (
            torch.autograd.grad(outputs[1], edge, g_sw)[0] if return_sw else None
        )
        return outputs, gradient, sw_gradient

    actual, gradient, sw_gradient = evaluate(edge_env_mat)
    expected, reference_gradient, reference_sw_gradient = evaluate(edge_ref)
    value_tol, grad_tol = (1e-5, 1e-3) if dtype == torch.float32 else (1e-10, 1e-8)
    for value, reference in zip(actual, expected, strict=True):
        assert (value - reference).abs().max() < value_tol
    error = (gradient - reference_gradient).abs().max()
    assert error < grad_tol * (reference_gradient.abs().max() + 1e-30)
    if return_sw:
        assert sw_gradient is not None and reference_sw_gradient is not None
        assert torch.equal(
            sw_gradient[~edge_mask], torch.zeros_like(sw_gradient[~edge_mask])
        )
        sw_error = (sw_gradient - reference_sw_gradient).abs().max()
        assert sw_error < grad_tol * (reference_sw_gradient.abs().max() + 1e-30)

    if not return_sw:

        def evaluate_edge(edge: torch.Tensor) -> torch.Tensor:
            return edge_env_mat(
                edge, center_type, davg, dstd, 6.0, 2.0, edge_mask=edge_mask
            ).sum()

        graph = make_fx(
            evaluate_edge, tracing_mode="fake", _allow_non_fake_inputs=True
        )(edge_vec)
        assert any("edge_env_mat.default" in str(n.target) for n in graph.graph.nodes)
