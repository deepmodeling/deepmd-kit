# SPDX-License-Identifier: LGPL-3.0-or-later
"""Edge environment matrix, switch and their coordinate pullbacks."""

from unittest.mock import (
    patch,
)

import pytest
import torch

from deepmd.dpmodel.neighbor.environment.matrix import (
    EnvMat,
)
from deepmd.dpmodel.neighbor.environment.matrix import edge_env_mat as edge_ref
from deepmd.execution.kernels.device.nv.graph import (
    env_mat,
)
from deepmd.execution.kernels.device.nv.launch.policy import (
    triton_available,
)
from deepmd.execution.runtime.target import (
    backend_device,
)

requires_triton = (
    pytest.mark.cuda_ci,
    pytest.mark.skipif(
        not triton_available(backend_device()),
        reason="CUDA and Triton are required for the edge environment kernel",
    ),
)


pytestmark = pytest.mark.usefixtures("kernel_device")


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_ci),
        pytest.param("cuda", marks=requires_triton),
    ],
)
def test_protected_overlap_and_virtual_center(device: str) -> None:
    """An empty virtual row and an overlapping real pair have finite pullbacks."""
    coord = torch.tensor(
        [[[torch.nan, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.25, 0.0, 0.0]]],
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    types = torch.tensor([[-1, 0, 1, 1]], device=device)
    neighbors = torch.tensor([[[-1, -1], [2, 3], [3, -1]]], device=device)
    mean = torch.arange(16, device=device, dtype=coord.dtype).reshape(2, 2, 4)
    std = torch.full_like(mean, 2.0)
    reference = EnvMat(6.0, 1.0, 0.3).call(coord, types, neighbors, mean, std)
    with patch.object(env_mat, "wrap_triton", wraps=env_mat.wrap_triton) as launches:
        observed = torch.ops.deepmd_triton.env_mat(
            coord, neighbors, types[:, :3], mean, std, 6.0, 1.0, False, 0.3, False
        )
        (gradient,) = torch.autograd.grad(sum(y.sum() for y in observed), coord)
    if device == "cuda":
        launches.assert_any_call(env_mat._env_mat_fwd_kernel)
        launches.assert_any_call(env_mat._env_mat_bwd_kernel)
    torch.testing.assert_close(observed, reference)
    (expected,) = torch.autograd.grad(sum(y.sum() for y in reference), coord)
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(gradient, expected)


@pytest.mark.parametrize(
    ("device_name", "dtype", "return_sw"),
    [
        pytest.param("cpu", torch.float32, True, marks=pytest.mark.cpu_ci),
        pytest.param("cuda", torch.float32, False, marks=requires_triton),
        pytest.param("cuda", torch.float32, True, marks=requires_triton),
        pytest.param("cuda", torch.float64, True, marks=requires_triton),
    ],
)
def test_edge_values_and_gradient(
    device_name: str,
    dtype: torch.dtype,
    return_sw: bool,
) -> None:
    """Compare environment and switch pullbacks on padded and masked edges."""
    device = torch.device(device_name)
    n_edge, ntypes = (4000 if device_name == "cuda" else 32), 3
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
        native: bool,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor | None]:
        edge = edge_vec.detach().requires_grad_()
        if native:
            values = torch.ops.deepmd_triton.edge_env_mat(
                edge, center_type, edge_mask, davg, dstd, 6.0, 2.0, 0.0
            )
        else:
            values = edge_ref(
                edge,
                center_type,
                davg,
                dstd,
                6.0,
                2.0,
                edge_mask=edge_mask,
                return_sw=True,
            )
        outputs = values if return_sw else values[:1]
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

    with patch.object(env_mat, "wrap_triton", wraps=env_mat.wrap_triton) as launches:
        actual, gradient, sw_gradient = evaluate(True)
    if device_name == "cuda" and dtype == torch.float32:
        launches.assert_any_call(env_mat._edge_env_mat_fwd_kernel)
        launches.assert_any_call(env_mat._edge_env_mat_bwd_kernel)
    expected, reference_gradient, reference_sw_gradient = evaluate(False)
    value_tol, grad_tol = (1e-5, 1e-3) if dtype == torch.float32 else (1e-10, 1e-8)
    torch.testing.assert_close(actual, expected, atol=value_tol, rtol=0)
    assert gradient.shape == reference_gradient.shape
    error = (gradient - reference_gradient).abs().max()
    assert error < grad_tol * (reference_gradient.abs().max() + 1e-30)
    if return_sw:
        assert sw_gradient is not None and reference_sw_gradient is not None
        assert sw_gradient.shape == reference_sw_gradient.shape
        assert torch.equal(
            sw_gradient[~edge_mask], torch.zeros_like(sw_gradient[~edge_mask])
        )
        sw_error = (sw_gradient - reference_sw_gradient).abs().max()
        assert sw_error < grad_tol * (reference_sw_gradient.abs().max() + 1e-30)


@pytest.mark.parametrize(
    ("dtype", "distance", "exponential", "frames"),
    [
        (torch.float16, 0.01, False, 1),
        (torch.float64, 1.05, True, 1),
        (torch.float32, 0.01, False, 0),
    ],
)
def test_dense_coordinate_gradient(
    dtype: torch.dtype, distance: float, exponential: bool, frames: int
) -> None:
    """Differentiate short bonds, the exponential cutoff and empty batches."""
    coord = torch.tensor([[[0.0, 0.0, 0.0], [distance, 0.0, 0.0]]], dtype=dtype)[
        :frames
    ].requires_grad_()
    neighbors = torch.ones((frames, 1, 1), dtype=torch.long)
    types = torch.zeros((frames, 2), dtype=torch.long)
    mean = torch.zeros(1, 1, 4, dtype=dtype)
    std = torch.ones_like(mean)
    expected = EnvMat(1.05, 1.0, use_exp_switch=exponential).call(
        coord, types, neighbors, mean, std
    )
    observed = torch.ops.deepmd_triton.env_mat(
        coord, neighbors, types[:, :1], mean, std, 1.05, 1.0, False, 0.0, exponential
    )
    torch.testing.assert_close(observed, expected)
    index = 2 if exponential else 0
    (gradient,) = torch.autograd.grad(observed[index].sum(), coord)
    (reference,) = torch.autograd.grad(expected[index].sum(), coord)
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(gradient, reference)
