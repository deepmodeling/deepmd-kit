# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 hemispherical quadrature and export dispatch."""

from copy import (
    deepcopy,
)

import numpy as np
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
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

_HEMISPHERE_POINTS = [(1, 3), (2, 12), (3, 16), (4, 32), (5, 42), (6, 68)]


def _grid(degree: int, channels: int, seed: int) -> SO3GridNet:
    return SO3GridNet(
        lmax=degree,
        kmax=0,
        channels=channels,
        mode="self",
        op_type="glu",
        layout="ndfc",
        parity=True,
        precision="float32",
        trainable=False,
        seed=seed,
    )


@pytest.mark.parametrize(("degree", "points"), _HEMISPHERE_POINTS)
def test_sphere_product(degree: int, points: int) -> None:
    """The halved parity grid keeps every product the kernel evaluates."""
    grid = _grid(degree, channels=4, seed=7).cpu()

    def product() -> torch.Tensor:
        to_grid = grid._to_grid_mat.double()
        tensor = grid._from_grid_mat.double() @ (
            to_grid[:, :, None] * to_grid[:, None, :]
        ).flatten(1)
        slots = to_grid.shape[1]
        return tensor.reshape(slots, slots, slots)

    before = product()
    orders = np.arange(degree + 1)
    parity = np.repeat(orders % 2, 2 * orders + 1)
    # Even output rows read equal-parity operand products and odd rows read
    # opposite-parity ones, so the integral stays even under inversion.
    retained = (
        parity[:, None, None] ^ parity[None, :, None] ^ parity[None, None, :]
    ) == 0
    prepare_sphere_grid(grid)
    assert grid._grid_size == points
    assert grid._project_inversion
    split = grid._grid_even_count
    np.testing.assert_array_equal(
        grid._grid_order[:split].cpu(), np.flatnonzero(parity == 0)
    )
    np.testing.assert_array_equal(
        grid._grid_order[split:].cpu(), np.flatnonzero(parity)
    )
    # The omitted triples integrate to zero over an inversion-closed rule.
    assert before[~retained].abs().max().item() <= 1e-12
    torch.testing.assert_close(
        product()[retained], before[retained], rtol=2e-7, atol=1e-7
    )


def test_halved_grid_matches_full_projection() -> None:
    """The halved parity product reproduces the full grid product on CPU."""
    degree = 3
    grid = _grid(degree, channels=8, seed=13).cpu()
    reference = deepcopy(grid).eval()
    grid = grid.eval()
    prepare_sphere_grid(grid)
    x = torch.randn(
        5,
        (degree + 1) ** 2,
        1,
        grid.query_channels,
        device="cpu",
        generator=torch.Generator(device="cpu").manual_seed(13),
    )
    torch.testing.assert_close(grid(x), reference(x), rtol=2e-5, atol=2e-6)


@pytest.mark.cuda_ci
@pytest.mark.skipif(
    not is_nvidia(env.DEVICE) or not torch.cuda.is_available(),
    reason="requires an NVIDIA GPU",
)
@pytest.mark.parametrize(("degree", "points"), _HEMISPHERE_POINTS)
def test_halved_grid_fused_matches_full(
    degree: int, points: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The single-frame parity kernel serves every halved sphere grid."""
    assert grid_pair.op_available()
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    grid = _grid(degree, channels=64, seed=23)
    reference = deepcopy(grid).to(env.DEVICE).eval()
    prepare_sphere_grid(grid)
    grid = grid.to(env.DEVICE).eval()
    functions = select_functions(grid, device=grid._to_grid_mat.device)
    assert grid._grid_size == points
    assert grid._project_inversion
    assert functions.layers[grid].inference is not None
    rng = torch.Generator(device=env.DEVICE).manual_seed(29)
    x = torch.randn(
        5, (degree + 1) ** 2, 1, grid.query_channels, device=env.DEVICE, generator=rng
    )
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as trace:
        result = grid(x, functions=functions)
    names = {event.key for event in trace.key_averages()}
    assert "deepmd::dpa4_grid_pair" in names
    torch.testing.assert_close(result, reference(x), rtol=2e-5, atol=2e-6)


@pytest.mark.cuda_ci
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
    functions = select_functions(grid, device=grid._to_grid_mat.device)
    x = torch.randn(
        3,
        9,
        1,
        grid.query_channels,
        device="cpu",
        generator=torch.Generator(device="cpu").manual_seed(11),
    )
    dense = deepcopy(grid)
    reference = dense(x)
    torch.testing.assert_close(grid(x, functions=functions), reference)
    exported = torch.export.export(grid, (x,), strict=False)
    torch.testing.assert_close(exported.module()(x), reference)
    trace = make_fx(grid, tracing_mode="symbolic", _allow_non_fake_inputs=True)
    torch.testing.assert_close(trace(x)(x), reference)

    functions = select_functions(grid, device=torch.device("cuda"), deployment=True)
    trace = make_fx(
        lambda value: grid(value, functions=functions),
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
    )
    traced = trace(x)
    assert any(
        n.target == torch.ops.deepmd.dpa4_grid_pair.default for n in traced.graph.nodes
    )
