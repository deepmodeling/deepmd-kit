# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 sphere quadrature and CUDA inference weight layouts."""

from copy import (
    deepcopy,
)

import numpy as np
import pytest
import torch

from deepmd.execution.descriptors.dpa4_nn.grid_net import (
    SO3GridNet,
    prepare_sphere_grid,
)
from deepmd.execution.kernels.dispatch import (
    set_dpa4_export_device,
)
from deepmd.execution.kernels.dpa4.gpu.nv.cuda import (
    grid_pair,
)
from deepmd.execution.kernels.dpa4.gpu.nv.cuda.so2_conv import (
    pack_conv_weight,
)
from deepmd.execution.kernels.dpa4.sphere_grid import (
    verified_grid_tables,
)


@pytest.mark.parametrize(
    ("degree", "points"), [(1, 3), (2, 12), (3, 16), (4, 32), (5, 42), (6, 68)]
)
def test_sphere_product(degree: int, points: int) -> None:
    """The halved parity grid keeps every product the kernel evaluates."""
    grid = SO3GridNet(
        lmax=degree,
        kmax=0,
        channels=4,
        mode="self",
        op_type="glu",
        layout="ndfc",
        parity=True,
        precision="float32",
        trainable=False,
        seed=7,
    ).cpu()

    def product() -> torch.Tensor:
        to_grid = grid._to_grid_mat.double()
        tensor = grid._from_grid_mat.double() @ (
            to_grid[:, :, None] * to_grid[:, None, :]
        ).flatten(1)
        slots = to_grid.shape[1]
        return tensor.reshape(slots, slots, slots)

    before = product()
    slots = before.shape[0]
    parity = np.zeros(slots, dtype=np.int64)
    parity[np.asarray(grid._grid_odd)] = 1
    # Even output rows read equal-parity operand products and odd rows read
    # opposite-parity ones, so the integral stays even under inversion.
    retained = (
        parity[:, None, None] ^ parity[None, :, None] ^ parity[None, None, :]
    ) == 0
    prepare_sphere_grid(grid)
    assert grid._grid_size == points
    assert grid._project_inversion
    # The omitted triples integrate to zero over an inversion-closed rule.
    assert before[~retained].abs().max().item() <= 1e-12
    torch.testing.assert_close(
        product()[retained], before[retained], rtol=2e-7, atol=1e-7
    )

    if degree in (5, 6):
        polar, fourier, order = verified_grid_tables(grid, scalar_only=False)
        assert not order.numel()
        # Multiplication by the constant field preserves every coefficient.
        indices = torch.arange(slots)
        ell = indices.sqrt().long()
        m = indices - ell * (ell + 1)
        basis = polar.double()[:, :, None, :] * fourier.double()[:, degree + m]
        diagonal = (basis[0] * basis[1]).sum((0, 1))
        torch.testing.assert_close(
            diagonal, torch.ones_like(diagonal), atol=2e-7, rtol=0
        )

        # A changed non-scalar analysis coefficient must retain the loaded rule.
        grid._from_grid_t[0, -1] += 0.25
        original = grid._to_grid_mat, grid._from_grid_t, grid._grid_order
        torch.testing.assert_close(
            verified_grid_tables(grid, scalar_only=False), original
        )


def test_halved_grid_matches_full_projection(degree: int = 3) -> None:
    """The halved parity product reproduces the full grid product on CPU."""
    grid = SO3GridNet(
        lmax=degree,
        kmax=0,
        channels=8,
        mode="self",
        op_type="glu",
        layout="ndfc",
        parity=True,
        precision="float32",
        trainable=False,
        seed=13,
    ).cpu()
    reference = deepcopy(grid).eval()
    grid = grid.eval()
    prepare_sphere_grid(grid)
    x = torch.randn(5, (degree + 1) ** 2, 1, grid.query_channels, device="cpu")
    torch.testing.assert_close(grid(x), reference(x), rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("degree", "points"), [(1, 3), (2, 12), (3, 16), (4, 32), (5, 42), (6, 68)]
)
def test_halved_grid_fused_matches_full(
    degree: int, points: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The single-frame parity kernel serves every halved sphere grid."""
    if not grid_pair.op_available():
        pytest.skip("requires the DPA4 CUDA grid pair operator")
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    options = {
        "lmax": degree,
        "kmax": 0,
        "channels": 64,
        "mode": "self",
        "op_type": "glu",
        "layout": "ndfc",
        "parity": True,
        "precision": "float32",
        "trainable": False,
        "seed": 23,
    }
    grid = SO3GridNet(**options)
    reference = deepcopy(grid).cuda().eval()
    prepare_sphere_grid(grid)
    grid = grid.cuda().eval()
    assert grid._grid_size == points
    assert grid._project_inversion
    assert grid._grid_pair_fn is not None
    rng = torch.Generator(device="cuda").manual_seed(29)
    x = torch.randn(
        5, (degree + 1) ** 2, 1, grid.query_channels, device="cuda", generator=rng
    )
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as trace:
        result = grid(x)
    names = {event.key for event in trace.key_averages()}
    assert "deepmd::dpa4_grid_pair" in names
    torch.testing.assert_close(result, reference(x), rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("slots", "width"), [(4, 48), (16, 48), (25, 128), (36, 256), (49, 512)]
)
def test_sphere_grid_adjoint(slots: int, width: int) -> None:
    """The last partial warp and every sphere slot participate in both adjoints."""
    if not grid_pair.op_available():
        pytest.skip("requires the DPA4 CUDA grid pair operator")
    rng = torch.Generator(device="cuda").manual_seed(17)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=rng, device="cuda")

    left = sample(3, slots, width).requires_grad_()
    right = sample(3, slots, width).requires_grad_()
    to_grid = sample(2 * slots, slots) / slots**0.5
    from_grid = sample(2 * slots, slots) / (2 * slots) ** 0.5
    result = grid_pair.grid_pair(left, right, to_grid, from_grid)
    t, f = to_grid.double(), from_grid.double().T
    expected = f @ ((t @ left.double()) * (t @ right.double()))
    grad = sample(*left.shape)
    actual = torch.autograd.grad(result, (left, right), grad)
    reference = torch.autograd.grad(expected, (left, right), grad.double())
    for a, b in zip((result, *actual), (expected, *reference), strict=True):
        torch.testing.assert_close(a, b.float(), rtol=8e-6, atol=4e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kmax", "width", "focus", "branches", "fused"),
    [
        (0, 48, 1, 1, True),
        (0, 32, 2, 1, True),
        (0, 48, 2, 1, True),
        (1, 16, 1, 2, True),
        (1, 16, 1, 1, False),
        (1, 32, 2, 1, False),
    ],
)
def test_grid_dispatch_uses_operand_layout(
    kmax: int,
    width: int,
    focus: int,
    branches: int,
    fused: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both the grid product and its adjoint use the actual projected width."""
    if not grid_pair.op_available():
        pytest.skip("requires the DPA4 CUDA grid pair operator")
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    grid = SO3GridNet(
        lmax=2,
        kmax=kmax,
        channels=width,
        n_focus=focus,
        mode="self",
        op_type="branch" if branches > 1 else "glu",
        grid_branches=branches,
        layout="ndfc",
        parity=bool(kmax),
        precision="float32",
        trainable=False,
        seed=31,
    )
    grid = grid.cuda().eval()
    dense = deepcopy(grid)
    dense._grid_pair_fn = None
    rng = torch.Generator(device="cuda").manual_seed(17)
    x = torch.randn(7, 9, focus, grid.query_channels, device="cuda", generator=rng)
    x.requires_grad_()
    reference = dense(x)
    cotangent = torch.randn(reference.shape, device="cuda", generator=rng)
    (reference_grad,) = torch.autograd.grad(reference, x, cotangent)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as trace:
        result = grid(x)
        (grad,) = torch.autograd.grad(result, x, cotangent)
    names = {event.key for event in trace.key_averages()}
    assert ("deepmd::dpa4_grid_pair" in names) == fused
    assert ("deepmd::dpa4_grid_pair_backward" in names) == fused
    torch.testing.assert_close(result, reference, rtol=1e-5, atol=3e-6)
    torch.testing.assert_close(grad, reference_grad, rtol=1e-5, atol=3e-6)


def test_grid_dispatch_on_cpu_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU evaluation uses the reference, while CUDA export keeps the registered op."""
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    if not grid_pair.op_available():
        pytest.skip("requires the DPA4 CUDA grid pair operator")
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    grid = SO3GridNet(
        lmax=2,
        kmax=0,
        channels=48,
        mode="self",
        op_type="glu",
        layout="ndfc",
        precision="float32",
        trainable=False,
        seed=11,
    )
    grid = grid.cpu().eval()
    x = torch.randn(3, 9, 1, grid.query_channels, device="cpu")
    dense = deepcopy(grid)
    dense._grid_pair_fn = None
    reference = dense(x)
    torch.testing.assert_close(grid(x), reference)
    exported = torch.export.export(grid, (x,), strict=False)
    torch.testing.assert_close(exported.module()(x), reference)
    trace = make_fx(grid, tracing_mode="symbolic", _allow_non_fake_inputs=True)
    torch.testing.assert_close(trace(x)(x), reference)

    set_dpa4_export_device(grid, torch.device("cuda"))
    traced = trace(x)
    assert any(
        n.target == torch.ops.deepmd.dpa4_grid_pair.default for n in traced.graph.nodes
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("degree", "kmax", "channels", "full"),
    [
        (2, 0, 32, True),
        (3, 0, 32, False),
        (2, 1, 8, True),
        (3, 0, 8, False),
    ],
)
def test_underintegrated_scalar_readout(
    degree: int,
    kmax: int,
    channels: int,
    full: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An underintegrated grid retains its scalar readout when the CUDA path is enabled."""
    if not grid_pair.op_available():
        pytest.skip("requires the DPA4 CUDA operators")
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    grid = SO3GridNet(
        lmax=degree,
        kmax=kmax,
        lebedev_precision=3,
        channels=channels,
        mode="self",
        op_type="glu",
        layout="ndfc",
        parity=True,
        precision="float32",
        trainable=False,
        seed=31,
    )
    grid = grid.cuda().eval()
    rng = torch.Generator(device="cuda").manual_seed(19)
    x = torch.randn(
        5, (degree + 1) ** 2, 1, grid.query_channels, device="cuda", generator=rng
    )
    expected_grid = grid(x)[:, :1]
    expected_inner_product = grid._forward(x, None, None, scalar_only=True)
    actual = grid.call_scalar(x)
    assert (expected_grid - expected_inner_product).abs().max() > 1e-5
    expected = expected_grid if full else expected_inner_product
    torch.testing.assert_close(actual, expected)


def test_convolution_weight_planes() -> None:
    """Both orientations pack four consecutive reduction coefficients per vector."""
    weight = torch.arange(3 * 2 * 8 * 12, dtype=torch.float32).reshape(3, 2, 8, 12)
    planes = pack_conv_weight(weight)
    for plane, matrix in zip(planes.unbind(0), (weight, weight.mT), strict=True):
        # Recover the logical K,N axes from the physical K/4,N,4 vectors.
        layers, streams, k, n = matrix.shape
        restored = plane.reshape(layers, streams, k // 4, n, 4).transpose(-2, -1)
        torch.testing.assert_close(restored.reshape_as(matrix), matrix, rtol=0, atol=0)
