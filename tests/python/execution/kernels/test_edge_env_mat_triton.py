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

from deepmd.dpmodel.neighbor.graph.env import edge_env_mat as edge_ref
from deepmd.execution.kernels.environment.gpu.nv.env_mat import (
    TRITON_AVAILABLE,
    edge_env_mat,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not TRITON_AVAILABLE,
    reason="CUDA and Triton are required for the edge environment kernel",
)


@pytest.mark.parametrize(
    ("dtype", "return_sw"),
    [(torch.float32, False), (torch.float32, True), (torch.float64, True)],
)
def test_edge_values_and_gradient(
    dtype: torch.dtype, return_sw: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare independent switch and environment cotangents, including padding."""
    monkeypatch.setenv("DP_TRITON_INFER", "1")
    device = torch.device("cuda")
    n_edge, ntypes = 4000, 3
    g = torch.Generator(device=device).manual_seed(0)
    edge_vec = torch.randn(n_edge, 3, generator=g, device=device, dtype=dtype) * 2.0
    edge_mask = torch.rand(n_edge, generator=g, device=device) > 0.2
    edge_vec[~edge_mask] = 0.0
    center_type = torch.randint(0, ntypes, (n_edge,), generator=g, device=device)
    davg = torch.randn(ntypes, 4, generator=g, device=device, dtype=dtype)
    dstd = 0.5 + torch.rand(ntypes, 4, generator=g, device=device, dtype=dtype)
    g_env = torch.randn(n_edge, 4, generator=g, device=device, dtype=dtype)
    g_sw = torch.randn(n_edge, 1, generator=g, device=device, dtype=dtype)

    def evaluate(operator: Callable) -> tuple[torch.Tensor, ...]:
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
        (gradient,) = torch.autograd.grad(outputs, edge, cotangents)
        return (*outputs, gradient)

    *actual, gradient = evaluate(edge_env_mat)
    *expected, reference_gradient = evaluate(edge_ref)
    value_tol, grad_tol = (1e-5, 1e-3) if dtype == torch.float32 else (1e-10, 1e-8)
    for value, reference in zip(actual, expected, strict=True):
        assert (value - reference).abs().max() < value_tol
    error = (gradient - reference_gradient).abs().max()
    assert error < grad_tol * (reference_gradient.abs().max() + 1e-30)

    if not return_sw:

        def evaluate_edge(edge: torch.Tensor) -> torch.Tensor:
            return edge_env_mat(
                edge, center_type, davg, dstd, 6.0, 2.0, edge_mask=edge_mask
            ).sum()

        graph = make_fx(
            evaluate_edge, tracing_mode="fake", _allow_non_fake_inputs=True
        )(edge_vec)
        assert any("edge_env_mat.default" in str(n.target) for n in graph.graph.nodes)
