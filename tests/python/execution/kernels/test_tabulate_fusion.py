# SPDX-License-Identifier: LGPL-3.0-or-later
"""Quintic spline values and derivatives through the native Torch operators."""

import pytest
import torch
from numpy.polynomial import (
    Polynomial,
)

from deepmd.dpmodel.compression.tabulate import (
    tabulate_fusion,
)
from deepmd.execution.runtime.cxx_op import (
    has_op,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

pytestmark = pytest.mark.skipif(
    not has_op("tabulate_fusion_se_r", DEVICE),
    reason="Native tabulation is unavailable on the selected device",
)
_requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not has_op("tabulate_fusion_se_r", "cuda"),
    reason="Requires GPU tabulation",
)


def _spline(
    x: torch.Tensor, width: int, *, angular: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand a C² spline in local powers and evaluate its global formula."""
    lower = -1 if angular else 0
    info = torch.tensor([lower, 1, 2, 0.5, 1], dtype=x.dtype, device="cpu")
    knots = [-2, -1, -0.5, 0, 0.5, 1] if angular else [0, 0.5, 1]
    coefficients = []
    for knot in knots:
        t = Polynomial([knot, 1])
        p = (1 + t / 4) ** 5
        if knot >= 1:
            p -= (t - 1) ** 3
        coefficients.append(p.coef.tolist())
    scale = torch.arange(1, width + 1, device=x.device, dtype=x.dtype) / width
    table = x.new_tensor(coefficients)[:, None, :] * scale[:, None]
    values = (1 + x / 4) ** 5 - torch.relu(x - 1) ** 3
    return table.flatten(1), info, values[..., None] * scale


def _weights(x: torch.Tensor) -> torch.Tensor:
    return torch.linspace(
        0.125, 0.75, x.numel(), device=x.device, dtype=x.dtype
    ).reshape_as(x)


def _check(actual: torch.Tensor, expected: torch.Tensor, *inputs: torch.Tensor) -> None:
    """Check the input gradients and their derivative with respect to the cotangent."""
    dy = _weights(expected).requires_grad_()
    directions = tuple(_weights(t) for t in inputs)

    def derivatives(y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        first = torch.autograd.grad(y, inputs, dy, create_graph=True)
        (second,) = torch.autograd.grad(first, dy, directions)
        return y, *first, second

    tol = 1e-10 if actual.dtype == torch.float64 else 1e-5
    torch.testing.assert_close(
        derivatives(actual), derivatives(expected), atol=tol, rtol=tol
    )


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_radial_and_angular(dtype: torch.dtype) -> None:
    x = torch.tensor(
        [[0.25, 0.5, 0.75], [1, 1.25, 1.75]],
        dtype=dtype,
        device=DEVICE,
        requires_grad=True,
    )
    table, info, expected = _spline(x, 8)
    _check(torch.ops.deepmd.tabulate_fusion_se_r(table, info, x, 8)[0], expected, x)

    # SE-T differentiates the spline argument and the angular prefactor
    # separately. SE-T-TEBD retains each pair and has no prefactor.
    angles = torch.cat((-x, x), dim=0).detach().view(2, 2, 3).requires_grad_()
    points = (0.8 * angles.detach()).view(-1, 1).requires_grad_()
    table, info, values = _spline(points, 4, angular=True)
    values = values.view(2, 2, 3, 4)
    args = table, info, points, angles, 4
    _check(
        torch.ops.deepmd.tabulate_fusion_se_t(*args)[0],
        (values * angles[..., None]).sum((1, 2)),
        points,
        angles,
    )
    _check(torch.ops.deepmd.tabulate_fusion_se_t_tebd(*args)[0], values, points)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_radial_endpoint_without_coarse_intervals(dtype: torch.dtype) -> None:
    """A fine-only grid extends the tangent of its last interval."""
    x = torch.tensor(
        [[0.75, 1.0, 1.25]], dtype=dtype, device=DEVICE, requires_grad=True
    )
    # The spline represents x squared on [0, 1]. A distinct trailing
    # coefficient exposes any read past the final row of the view.
    storage = x.new_tensor(
        [[0, 0, 1, 0, 0, 0], [0.25, 1, 1, 0, 0, 0], [100, 0, 0, 0, 0, 0]]
    )
    table = storage[:2]
    info = torch.tensor([0, 1, 1, 0.5, 1], dtype=dtype, device="cpu")
    expected = torch.where(x < 1, x.square(), 2 * x - 1).unsqueeze(-1)
    _check(torch.ops.deepmd.tabulate_fusion_se_r(table, info, x, 1)[0], expected, x)
    _check(tabulate_fusion(table, info, x, 1), expected, x)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("components", [4, 9, 16, 25])
def test_moment_padding(dtype: torch.dtype, components: int) -> None:
    """Only sorted rows permit folding from the first padding sentinel."""
    # A wide lmax=4 moment exceeds the default shared memory of a single block.
    width = 8 if components < 25 else (256 if dtype == torch.float64 else 512)
    x = torch.tensor(
        [[0.5, 1.5, 0.5], [0.25, 0.75, 1.25]],
        device=DEVICE,
        dtype=dtype,
        requires_grad=True,
    )
    table, info, values = _spline(x, width)
    basis = _weights(x.new_empty(2, 3, components))
    basis[0, 0, 1:] = 0
    basis.requires_grad_()
    gate = _weights(x.new_empty(6, width)).requires_grad_()

    def reference(embedding: torch.Tensor, is_sorted: bool) -> torch.Tensor:
        terms = basis[..., None] * embedding[:, :, None, :]
        # Only the first row has a sentinel followed by a real neighbor.
        if is_sorted:
            return torch.stack((3 * terms[0, 0], terms[1].sum(0)))
        return terms.sum(1)

    args = table, info, x, basis
    _check(
        torch.ops.deepmd.tabulate_fusion_se_a(*args, width)[0],
        reference(values, True),
        x,
        basis,
    )
    for is_sorted in (False, True):
        actual = torch.ops.deepmd.tabulate_fusion_se_atten(
            *args, gate, width, is_sorted
        )[0]
        _check(
            actual,
            reference(values * (1 + gate.view_as(values)), is_sorted),
            x,
            basis,
            gate,
        )


def test_strided_input() -> None:
    table = torch.zeros((1, 6), dtype=torch.float64, device=DEVICE)
    info = torch.tensor([0, 1, 1, 1, 1], dtype=table.dtype, device="cpu")
    with pytest.raises(RuntimeError, match="em must be contiguous"):
        torch.ops.deepmd.tabulate_fusion_se_r(table, info, table[:, ::2], 1)


@_requires_gpu
def test_table_device() -> None:
    """Only the interpolation bounds reside on the host for GPU tables."""
    table = torch.zeros((2, 6), dtype=torch.float64, device="cuda")
    info = torch.tensor([0, 1, 1, 1, 1], dtype=table.dtype, device="cpu")
    x = table.new_zeros(1, 1)
    basis = table.new_zeros(1, 1, 4)
    for weights, points in ((table.cpu(), x), (table, x.cpu())):
        with pytest.raises(RuntimeError, match="em must be on the same device"):
            torch.ops.deepmd.tabulate_fusion_se_r(weights, info, points, 1)
    with pytest.raises(RuntimeError, match="table_info must be on the CPU"):
        torch.ops.deepmd.tabulate_fusion_se_r(table, info.cuda(), x, 1)
    with pytest.raises(RuntimeError, match="two_embed must be on the same device"):
        torch.ops.deepmd.tabulate_fusion_se_atten(
            table, info, x, basis, x.cpu(), 1, True
        )
    for op in (
        torch.ops.deepmd.tabulate_fusion_se_t,
        torch.ops.deepmd.tabulate_fusion_se_t_tebd,
    ):
        with pytest.raises(RuntimeError, match="em_x must be on the same device"):
            op(table, info, x.cpu(), x.view(1, 1, 1), 1)


@_requires_gpu
@pytest.mark.parametrize("kind", ["se_r", "se_a", "se_atten", "se_t", "se_t_tebd"])
def test_launch_width(kind: str) -> None:
    """Check the forward width and the saved operands of both backward passes."""
    x = torch.zeros((1, 1), device="cuda", dtype=torch.float64, requires_grad=True)
    info = torch.tensor([0, 1, 1, 1, 1], dtype=x.dtype, device="cpu")
    op = getattr(torch.ops.deepmd, f"tabulate_fusion_{kind}")

    def forward(width: int) -> torch.Tensor:
        table = x.new_zeros(2, 6 * max(1, width))
        if kind == "se_r":
            return op(table, info, x, width)[0]
        if kind in ("se_t", "se_t_tebd"):
            table[:, 1::6] = 1
            return op(table, info, x, x.view(1, 1, 1), width)[0]
        basis = x.new_ones(1, 1, 4)
        if kind == "se_a":
            return op(table, info, x, basis, width)[0]
        gate = x.new_zeros(1, max(1, width))
        return op(table, info, x, basis, gate, width, True)[0]

    limit = "last_layer_size must be between 1 and 1024"
    positive = "last_layer_size must be positive"
    message = positive if kind == "se_t_tebd" else limit
    for width in (-1, 0):
        with pytest.raises(RuntimeError, match=message):
            forward(width)

    # SE-T-TEBD distributes the columns over fixed-size blocks.
    if kind == "se_t_tebd":
        y = forward(1025)
        assert y.shape[-1] == 1025
        _check(y, x.view(1, 1, 1, 1).expand_as(y), x)
        return

    with pytest.raises(RuntimeError, match=limit):
        forward(1025)
    shape = forward(2).shape

    def oversize(t: torch.Tensor) -> torch.Tensor:
        if t.shape == shape:
            return t.new_zeros(*shape[:-1], 1025)
        return t

    def offload(t: torch.Tensor) -> torch.Tensor:
        return t.cpu() if t.data_ptr() == x.data_ptr() else t

    cases = [(oversize, limit)]
    if kind == "se_r":
        cases.append((offload, "em must be on the same device"))
    for pack, message in cases:
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            y = forward(2)
        with pytest.raises(RuntimeError, match=message):
            torch.autograd.grad(y.sum(), x)
        y = forward(2)
        dy = torch.ones_like(y, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            (dx,) = torch.autograd.grad(y, x, dy, create_graph=True)
        with pytest.raises(RuntimeError, match=message):
            torch.autograd.grad(dx.sum(), dy)


@_requires_gpu
@pytest.mark.skipif(
    not torch.version.cuda,
    reason="Requires CUDA column tiling",
)
def test_wide_graph_replays_gradients() -> None:
    """Capture a partial column tile and both derivatives on the caller stream."""
    width = 513
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        # Every output column is x² times the environment basis.
        table = torch.zeros((1, width * 6), dtype=torch.float64, device="cuda")
        table[0, 2::6] = 1
        info = torch.tensor([0, 1, 1, 1, 1], dtype=table.dtype, device="cpu")
        x = table.new_full((1, 1), 0.25, requires_grad=True)
        basis = table.new_ones((1, 1, 25), requires_grad=True)
        dy = table.new_ones((1, 25, width), requires_grad=True)

        def evaluate() -> tuple[torch.Tensor, ...]:
            y = torch.ops.deepmd.tabulate_fusion_se_a(table, info, x, basis, width)[0]
            dx, db = torch.autograd.grad(y, (x, basis), dy, create_graph=True)
            (ddy,) = torch.autograd.grad(dx.sum() + db.sum(), dy)
            return y, dx, db, ddy

        evaluate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = evaluate()
        for value in (0.5, 0.75):
            x.detach().fill_(value)
            graph.replay()
            expected = (
                value**2,
                2 * value * 25 * width,
                value**2 * width,
                2 * value + value**2,
            )
            for actual, ref in zip(outputs, expected, strict=True):
                torch.testing.assert_close(actual, torch.full_like(actual, ref))
