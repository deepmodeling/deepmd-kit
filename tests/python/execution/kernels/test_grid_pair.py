# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 sphere quadrature, grid product dispatch and derivatives."""

from copy import (
    deepcopy,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
    SO3GridNet,
)
from deepmd.execution.kernels.dpa4.gpu.nv.cuda import (
    grid_pair,
)
from deepmd.execution.kernels.dpa4.selection import (
    prepare_sphere_grid,
    select_functions,
)
from deepmd.execution.kernels.dpa4.sphere_grid import (
    verified_grid_tables,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
)

pytestmark = pytest.mark.usefixtures("portable_baseline")
requires_grid = pytest.mark.skipif(
    not is_nvidia(backend_device_type()) or not grid_pair.op_available(),
    reason="Requires the DPA4 CUDA grid pair operator",
)


@pytest.mark.parametrize("degree", [5, 6])
def test_verified_grid_tables(degree: int) -> None:
    """A separable quadrature must reproduce the loaded grid's coefficients."""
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

    synthesis = grid._to_grid_mat.double()
    expected = torch.einsum(
        "gi,gj,gk->ijk", grid._from_grid_t.double(), synthesis, synthesis
    )
    prepare_sphere_grid(grid)
    slots = (degree + 1) ** 2
    polar, fourier, order = verified_grid_tables(grid, scalar_only=False)
    assert not order.numel()
    # Reflect the first octant under inversion, a half turn and azimuthal reflection.
    indices = torch.arange(slots)
    ell = indices.sqrt().long()
    m = indices - ell * (ell + 1)
    basis = polar.double()[:, :, None, :] * fourier.double()[:, degree + m]
    signs = torch.tensor([1, -1])
    inversion, turn, reflection = torch.cartesian_prod(signs, signs, signs).T[
        :, :, None
    ]
    factors = inversion**ell * turn ** m.abs() * reflection ** (m < 0).long()
    synthesis, analysis = (basis.flatten(1, 2)[:, :, None, :] * factors).flatten(1, 2)
    actual = torch.einsum("gi,gj,gk->ijk", analysis, synthesis, synthesis) / 8
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=0)

    # A changed non-scalar analysis coefficient must retain the loaded rule.
    grid._from_grid_t[0, -1] += 0.25
    original = grid._to_grid_mat, grid._from_grid_t, grid._grid_order
    torch.testing.assert_close(verified_grid_tables(grid, scalar_only=False), original)


@pytest.mark.cuda_ci
@requires_grid
@pytest.mark.parametrize(
    ("slots", "width"), [(4, 48), (16, 48), (25, 128), (36, 256), (49, 512)]
)
def test_sphere_grid_adjoint(slots: int, width: int) -> None:
    """The last partial warp and every sphere slot participate in both adjoints."""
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


@pytest.mark.cuda_ci
@requires_grid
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
    functions = select_functions(grid, device=grid._to_grid_mat.device)
    dense = deepcopy(grid)
    rng = torch.Generator(device="cuda").manual_seed(17)
    x = torch.randn(7, 9, focus, grid.query_channels, device="cuda", generator=rng)
    x.requires_grad_()
    reference = dense(x)
    cotangent = torch.randn(reference.shape, device="cuda", generator=rng)
    (reference_grad,) = torch.autograd.grad(reference, x, cotangent)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as trace:
        result = grid(x, functions=functions)
        (grad,) = torch.autograd.grad(result, x, cotangent)
    names = {event.key for event in trace.key_averages()}
    assert ("deepmd::dpa4_grid_pair" in names) == fused
    assert ("deepmd::dpa4_grid_pair_backward" in names) == fused
    torch.testing.assert_close(result, reference, rtol=1e-5, atol=3e-6)
    torch.testing.assert_close(grad, reference_grad, rtol=1e-5, atol=3e-6)


@pytest.mark.cuda_ci
@requires_grid
@pytest.mark.parametrize(
    ("degree", "kmax", "channels", "full"),
    [
        (2, 0, 32, True),
        (3, 0, 32, False),
        (2, 1, 8, True),
        (3, 0, 8, False),
    ],
)
def test_cuda_scalar_readout_preserves_underintegrated_quadrature_layouts(
    degree: int,
    kmax: int,
    channels: int,
    full: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only designated CUDA layouts read the scalar from the underintegrated grid."""
    options = {
        "lmax": degree,
        "kmax": kmax,
        "lebedev_precision": 3,
        "channels": channels,
        "mode": "self",
        "op_type": "glu",
        "layout": "ndfc",
        "parity": True,
        "precision": "float32",
        "trainable": False,
        "seed": 31,
    }
    reference = SO3GridNet(**options).cuda().eval()
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    grid = SO3GridNet(**options).cuda().eval()
    functions = select_functions(grid, device=grid._to_grid_mat.device)
    grid.load_state_dict(reference.state_dict())
    rng = torch.Generator(device="cuda").manual_seed(19)
    x = torch.randn(
        5, (degree + 1) ** 2, 1, grid.query_channels, device="cuda", generator=rng
    )
    # The unfused scalar path uses the Haar inner product. The full forward
    # integrates the same inputs on the underresolved quadrature.
    quadrature = reference(x)[:, :1]
    haar = reference.call_scalar(x)
    assert (quadrature - haar).abs().max() > 1e-5
    torch.testing.assert_close(
        grid.call_scalar(x, functions=functions), quadrature if full else haar
    )


@pytest.mark.cuda_ci
@requires_grid
@pytest.mark.parametrize("autocast", [False, True])
def test_grid_pair_eval_checks_actual_operand_dtype(
    monkeypatch: pytest.MonkeyPatch, autocast: bool
) -> None:
    """AMP grid products use the composition when operands exceed CUDA capability."""
    if autocast and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Native CUDA bfloat16 is required")
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    model = (
        SO3GridNet(
            lmax=2,
            mmax=2,
            kmax=1,
            channels=32,
            n_focus=1,
            mode="self",
            op_type="branch",
            layout="ndfc",
            parity=True,
            trainable=True,
            seed=17,
            precision="float32",
        )
        .cuda()
        .eval()
    )
    functions = select_functions(model, device=model._to_grid_mat.device)
    assert functions.layers[model].inference is not None
    original = grid_pair.grid_pair
    calls = []

    def fused(
        left: torch.Tensor,
        right: torch.Tensor,
        to_grid: torch.Tensor,
        from_grid: torch.Tensor,
        parity_order: torch.Tensor | None = None,
        even_count: int = 0,
    ) -> torch.Tensor:
        calls.append(left.dtype)
        return original(left, right, to_grid, from_grid, parity_order, even_count)

    monkeypatch.setattr(grid_pair, "grid_pair", fused)
    generator = torch.Generator(device="cuda").manual_seed(731)
    shape = (2, model.projector.coeff_dim // model.n_frames, 1, model.query_channels)
    query = torch.randn(shape, device="cuda", generator=generator)
    cotangent = torch.randn(
        2, shape[1], 1, model.output_channels, device="cuda", generator=generator
    )

    def evaluate() -> tuple[torch.Tensor, torch.Tensor]:
        value = query.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            output = model(value, functions=functions)
            loss = (output * cotangent).sum()
        gradient = torch.autograd.grad(loss, value)[0]
        return output.detach(), gradient.detach()

    actual = evaluate()
    assert bool(calls) is not autocast
    assert all(dtype == torch.float32 for dtype in calls)
    functions = type(functions)()
    expected = evaluate()
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            value,
            reference,
            atol=0.0 if autocast else 3e-5,
            rtol=0.0 if autocast else 3e-4,
        )
