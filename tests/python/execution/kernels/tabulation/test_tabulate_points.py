# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest
import torch
from numpy.polynomial import (
    Polynomial,
)

from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.execution.kernels.matching.registration import (
    has_op,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.python.execution.kernels.tabulation.derivatives import (
    check_derivatives,
)

pytestmark = pytest.mark.usefixtures("kernel_device")

_requires_native = pytest.mark.skipif(
    not has_op("tabulate_points", default_device()),
    reason="Native tabulation is unavailable on the selected device",
)

_implementations = pytest.mark.parametrize(
    "native",
    [False, pytest.param(True, marks=(pytest.mark.native_ci, _requires_native))],
)

_requires_gpu = pytest.mark.skipif(
    default_device().type != "cuda" or not has_op("tabulate_points", default_device()),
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
    directions = tuple(_weights(t) for t in inputs)
    check_derivatives(actual, expected, inputs, _weights(expected), directions)


@pytest.mark.native_ci
@_requires_native
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_radial_and_angular(dtype: torch.dtype) -> None:
    x = torch.tensor(
        [[0.25, 0.5, 0.75], [1, 1.25, 1.75]],
        dtype=dtype,
        device=default_device(),
        requires_grad=True,
    )
    table, info, expected = _spline(x, 8)
    radial = torch.ops.deepmd.tabulate_points(table, info, x.flatten(), False)
    _check(radial, expected.flatten(0, 1), x)

    angles = torch.cat((-x, x), dim=0).detach().flatten().requires_grad_()
    table, info, values = _spline(angles, 4, angular=True)
    angular = torch.ops.deepmd.tabulate_points(table, info, angles, True)
    _check(angular, values, angles)

    empty = angles.new_empty(0, requires_grad=True)
    result = torch.ops.deepmd.tabulate_points(table, info, empty, True)
    _check(result, empty[:, None].expand(0, 4), empty)


@_implementations
def test_interval_predecessors(native: bool) -> None:
    """Float32 rounding just below a grid transition keeps the preceding row."""
    fine = torch.tensor(0.3, dtype=torch.float32, device="cpu")
    coarse = torch.tensor(0.6, dtype=torch.float32, device="cpu")
    lo, hi = -fine, fine
    end = hi + coarse
    info = torch.stack((lo, hi, end, fine, coarse))
    table = torch.tensor(
        [[10.0, 2.0], [20.0, -1.0], [30.0, 4.0], [40.0, -3.0]],
        dtype=torch.float32,
        device=default_device(),
    )
    table = torch.nn.functional.pad(table, (0, 4))
    x_lo = torch.nextafter(lo, -end).to(default_device())
    x_hi = torch.nextafter(hi, lo).to(default_device())
    for angular in (True, False):
        if angular:
            points = torch.stack((x_lo, x_hi)).requires_grad_()
            expected = torch.stack(
                (
                    10.0 + 2.0 * (points[0] + end.to(default_device())),
                    30.0 + 4.0 * points[1],
                )
            )
            rows = table
        else:
            points = x_hi.unsqueeze(0).requires_grad_()
            expected = 20.0 - points
            rows = table[:3]
        result = (
            torch.ops.deepmd.tabulate_points(rows, info, points, angular)
            if native
            else tabulate_points([rows], [info], points, angular=angular)
        )
        _check(result, expected[:, None], points)


def test_mixed_precision_grid_and_derivatives() -> None:
    """Sub-ULP displacements retain their slope on the stored grid."""
    info = torch.tensor([0, 1.2, 2.4, 0.4, 0.4], dtype=torch.float32, device="cpu")
    # The grid has three intervals per region. In double precision the
    # rounded bounds would put the endpoint in a fourth coarse interval.
    upper, end, stride = info[1:4].to(device=default_device(), dtype=torch.float64)
    x = torch.stack((upper - 1e-9, end + 1e-9)).view(1, 2).requires_grad_()
    slopes = torch.arange(
        1, 7, device=default_device(), dtype=torch.float32, requires_grad=True
    )
    table = torch.nn.functional.pad(slopes[:, None], (1, 4))
    expected = torch.stack(
        (
            slopes[2] * (x[0, 0] - 2 * stride),
            slopes[5] * (x[0, 1] - (upper + 2 * stride)),
        )
    ).view(1, 2, 1)
    _check(tabulate_points([table], [info], x.flatten()), expected[0], x, slopes)


@_implementations
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_radial_endpoint_without_coarse_intervals(
    dtype: torch.dtype, native: bool
) -> None:
    """A fine-only grid extends the tangent of its last interval."""
    # The spline represents x squared on [0, 1]. A distinct trailing
    # coefficient exposes any read past the final row of the view.
    storage = torch.tensor(
        [[0, 0, 1, 0, 0, 0], [0.25, 1, 1, 0, 0, 0], [100, 0, 0, 0, 0, 0]],
        dtype=dtype,
        device=default_device(),
    )
    table = storage[:2]
    for end in (1.0, 0.5):
        info = torch.tensor([0, 1, end, 0.5, 1], dtype=dtype, device="cpu")
        x = torch.tensor(
            [[end - 0.25, end, end + 0.75]],
            dtype=dtype,
            device=default_device(),
            requires_grad=True,
        )
        expected = torch.where(x < end, x.square(), 2 * end * x - end**2).unsqueeze(-1)
        for view in (table, storage):
            result = (
                torch.ops.deepmd.tabulate_points(view, info, x.flatten(), False)
                if native
                else tabulate_points([view], [info], x.flatten())
            )
            _check(result, expected[0], x)


@pytest.mark.native_ci
@_requires_native
@pytest.mark.parametrize("angular", [False, True])
def test_endpoint_tangents(angular: bool) -> None:
    """Both ends of the stored grid extend the tangent of x squared."""
    # The last radial interval stops midway through the polynomial row.
    start, end = (-2.0, 2.0) if angular else (-1.0, 2.5)
    x = torch.tensor(
        [start - 0.25, end + 0.25],
        dtype=torch.float64,
        device=default_device(),
        requires_grad=True,
    )
    info = torch.tensor([-1.0, 1.0, end, 1.0, 1.0], dtype=x.dtype, device="cpu")
    knots = torch.arange(start, end, dtype=x.dtype, device=default_device())
    table = x.new_zeros(len(knots), 6)
    table[:, 0], table[:, 1], table[:, 2] = knots.square(), 2 * knots, 1
    endpoint = x.detach().clamp(start, end)
    values = endpoint * (2 * x - endpoint)
    _check(
        torch.ops.deepmd.tabulate_points(table, info, x, angular), values[:, None], x
    )


@pytest.mark.native_ci
@_requires_native
def test_strided_input() -> None:
    table = torch.zeros((1, 6), dtype=torch.float64, device=default_device())
    info = torch.tensor([0, 1, 1, 1, 1], dtype=table.dtype, device="cpu")
    with pytest.raises(RuntimeError, match="points must be contiguous"):
        torch.ops.deepmd.tabulate_points(table, info, table[0, ::2], False)


@pytest.mark.cuda_ci
@_requires_gpu
def test_table_device() -> None:
    """Only the interpolation bounds reside on the host for GPU tables."""
    table = torch.zeros((3, 6), dtype=torch.float64, device="cuda")
    info = torch.tensor([0, 1, 1, 1, 1], dtype=table.dtype, device="cpu")
    x = table.new_zeros(1, 1)
    for weights, points in ((table.cpu(), x), (table, x.cpu())):
        with pytest.raises(RuntimeError, match="points must be on the same device"):
            torch.ops.deepmd.tabulate_points(weights, info, points.flatten(), False)
    with pytest.raises(RuntimeError, match="table_info must be on the CPU"):
        torch.ops.deepmd.tabulate_points(table, info.cuda(), x.flatten(), False)


@pytest.mark.cuda_ci
@_requires_gpu
@pytest.mark.parametrize("angular", [False, True])
def test_launch_width(angular: bool) -> None:
    """Pointwise splines span blocks narrower than their output vectors."""
    x = torch.tensor(
        [0.2, 0.75, 1.25],
        device=default_device(),
        dtype=torch.float64,
        requires_grad=True,
    )
    table, info, expected = _spline(x, 1025, angular=angular)
    with pytest.raises(RuntimeError, match="last_layer_size must be positive"):
        torch.ops.deepmd.tabulate_points(table[:, :0], info, x, angular)
    _check(torch.ops.deepmd.tabulate_points(table, info, x, angular), expected, x)


@pytest.mark.native_ci
@_requires_native
def test_saved_operands_are_validated_in_both_backward_passes() -> None:
    """Saved tensor hooks must preserve table dimensions and operand devices."""
    # A radial lookup at 1.5 reads the second interval. A shorter leading view
    # still owns the same storage, so unchecked indexing would silently succeed.
    x = torch.tensor(
        [1.5], device=default_device(), dtype=torch.float64, requires_grad=True
    )
    info = torch.tensor([0, 1, 2, 1, 1], dtype=x.dtype, device="cpu")
    table = x.new_zeros(2, 12)
    table[:, 1::6] = 1

    def change_width(t: torch.Tensor) -> torch.Tensor:
        return t.new_zeros(t.size(0), 18) if t.dim() == 2 and t.size(1) == 12 else t

    def shrink(t: torch.Tensor) -> torch.Tensor:
        return t[:1] if t.dim() == 2 and t.size(1) == 12 else t

    def widen_bounds(t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1 and t.numel() == 5 and t.is_cpu:
            return torch.tensor([0.0, 1.0, 5.0, 1.0, 1.0], dtype=t.dtype, device="cpu")
        return t

    def offload(t: torch.Tensor) -> torch.Tensor:
        return t.cpu() if t.data_ptr() == x.data_ptr() else t

    cases = [
        (change_width, "six coefficients per output column"),
        (widen_bounds, "rows for table_info"),
        (shrink, "table rows"),
    ]
    if x.is_cuda:
        cases.append((offload, "points must be on the same device"))
    for pack, message in cases:
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            y = torch.ops.deepmd.tabulate_points(table, info, x, False)
        with pytest.raises(RuntimeError, match=message):
            torch.autograd.grad(y.sum(), x)
        y = torch.ops.deepmd.tabulate_points(table, info, x, False)
        dy = torch.ones_like(y, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            (dx,) = torch.autograd.grad(y, x, dy, create_graph=True)
        with pytest.raises(RuntimeError, match=message):
            torch.autograd.grad(dx.sum(), dy)


@pytest.mark.cuda_ci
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
        # Each column represents x squared.
        table = torch.zeros((1, width * 6), dtype=torch.float64, device="cuda")
        table[0, 2::6] = 1
        info = torch.tensor([0, 1, 1, 1, 1], dtype=table.dtype, device="cpu")
        x = table.new_full((1,), 0.25, requires_grad=True)
        dy = table.new_ones((1, width), requires_grad=True)

        def evaluate() -> tuple[torch.Tensor, ...]:
            y = torch.ops.deepmd.tabulate_points(table, info, x, False)
            (dx,) = torch.autograd.grad(y, x, dy, create_graph=True)
            (ddy,) = torch.autograd.grad(dx.sum(), dy)
            return y, dx, ddy

        evaluate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = evaluate()
        for value in (0.5, 0.75):
            x.detach().fill_(value)
            graph.replay()
            expected = (value**2, 2 * value * width, 2 * value)
            for actual, ref in zip(outputs, expected, strict=True):
                torch.testing.assert_close(actual, torch.full_like(actual, ref))


@pytest.mark.native_ci
@_requires_native
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize(
    ("bounds", "angular", "required"),
    [
        ([0.0, 1.0, 1.0, 0.5, 1.0], False, 2),
        ([0.0, 1.0, 2.0, 0.5, 1.0], False, 3),
        ([-1.0, 1.0, 2.0, 0.5, 1.0], True, 6),
        ([0.0, 1.0, 1.0, 1.0, 1.0], True, 3),
    ],
)
def test_truncated_table_rejected_at_exact_reachable_row_boundary(
    dtype: torch.dtype,
    bounds: list[float],
    angular: bool,
    required: int,
) -> None:
    """Tables must cover every row reachable by spline::locate in active precision."""
    info = torch.tensor(bounds, dtype=dtype, device="cpu")
    storage = torch.zeros((required + 1, 6), dtype=dtype, device=default_device())
    storage[:required, 0] = 2.0
    storage[required, 0] = 12345.0
    storage[required, 1] = 789.0
    x = torch.tensor(
        [bounds[2]], dtype=dtype, device=default_device(), requires_grad=True
    )

    # Exact row count succeeds and preserves endpoint derivatives without
    # reading the adjacent sentinel row, including when trailing rows remain.
    exact = storage[:required]
    expected = 2.0 + 0.0 * x.unsqueeze(-1)
    for view in (exact, storage):
        _check(torch.ops.deepmd.tabulate_points(view, info, x, angular), expected, x)
        _check(tabulate_points([view], [info], x, angular=angular), expected, x)

    # Removing the last reachable row must fail before launching the kernel.
    truncated = storage[: required - 1]
    with pytest.raises(RuntimeError, match="rows for table_info"):
        torch.ops.deepmd.tabulate_points(truncated, info, x, angular)


@pytest.mark.native_ci
@_requires_native
@pytest.mark.parametrize(
    ("orig", "cast", "angular", "rows", "bounds"),
    [
        (
            torch.float32,
            torch.float64,
            True,
            98,
            [
                -1.0500000715255737,
                1.0500000715255737,
                5.250000476837158,
                0.029999999329447746,
                0.30000001192092896,
                -1.0,
            ],
        ),
        (
            torch.float32,
            torch.float64,
            False,
            15,
            [
                -1.2000000476837158,
                3.000000238418579,
                6.000000476837158,
                0.30000001192092896,
                3.0,
                -1.0,
            ],
        ),
        (
            torch.float64,
            torch.float32,
            False,
            47,
            [-2.03, 1.05, 3.15, 0.07, 0.7, -1.0],
        ),
    ],
)
def test_precision_cast_reaching_past_table_is_rejected(
    orig: torch.dtype,
    cast: torch.dtype,
    angular: bool,
    rows: int,
    bounds: list[float],
) -> None:
    """Reject cross-precision table casts whose active-precision lookup exceeds rows."""
    info = torch.tensor(bounds, dtype=orig, device="cpu")
    storage = torch.zeros((rows + 1, 6), dtype=orig, device=default_device())
    storage[:rows, 0] = 2.0
    storage[rows, 0] = 12345.0
    storage[rows, 1] = 789.0
    table = storage[:rows]
    x = torch.tensor(
        [info[2].item()], dtype=orig, device=default_device(), requires_grad=True
    )

    y = torch.ops.deepmd.tabulate_points(table, info, x, angular)
    _check(y, 2.0 + 0.0 * x.unsqueeze(-1), x)

    cast_storage = storage.to(cast)
    cast_table = cast_storage[:rows]
    cast_info = info.to(cast)
    cast_x = x.detach().to(cast).requires_grad_()
    with pytest.raises(RuntimeError, match="rows for table_info"):
        torch.ops.deepmd.tabulate_points(cast_table, cast_info, cast_x, angular)


@pytest.mark.native_ci
@_requires_native
def test_invalid_metadata_and_dtype_mismatch() -> None:
    """Reject non-finite bounds, invalid intervals, and mismatched operand dtypes."""
    table = torch.zeros((4, 6), dtype=torch.float64, device=default_device())
    info = torch.tensor([0.0, 1.0, 2.0, 0.5, 1.0], dtype=torch.float64, device="cpu")
    x = torch.tensor([0.5], dtype=torch.float64, device=default_device())

    bad_infos = [
        ([float("nan"), 1.0, 2.0, 0.5, 1.0], False, "must be finite"),
        ([0.0, float("inf"), 2.0, 0.5, 1.0], False, "must be finite"),
        ([0.0, 1.0, 2.0, 0.0, 1.0], False, "fine stride must be positive"),
        ([0.0, 1.0, 2.0, 0.5, 0.0], False, "coarse stride must be positive"),
        ([2.0, 1.0, 2.0, 0.5, 1.0], False, "Invalid table_info bounds"),
        ([0.0, 1.0, -1.0, 0.5, 1.0], False, "Invalid table_info bounds"),
        ([0.0, 1.0, 1.0, 2.0, 1.0], False, "at least one fine interval"),
        ([0.0, 0.5, 2.0, 1.0, 1.0], False, "at least one fine interval"),
        ([-0.5, 0.5, 1.0, 0.5, 1.0], True, "at least one lower coarse interval"),
        ([-1.0, 1.0, 0.0, 0.5, 1.0], True, "Invalid table_info bounds"),
    ]
    for values, angular, pattern in bad_infos:
        bad = torch.tensor(values, dtype=torch.float64, device="cpu")
        with pytest.raises(RuntimeError, match=pattern):
            torch.ops.deepmd.tabulate_points(table, bad, x, angular)

    with pytest.raises(
        RuntimeError, match="cross-precision tabulation is not supported"
    ):
        torch.ops.deepmd.tabulate_points(table, info.float(), x, False)
    with pytest.raises(
        RuntimeError, match="cross-precision tabulation is not supported"
    ):
        torch.ops.deepmd.tabulate_points(table, info, x.float(), False)
    with pytest.raises(RuntimeError, match="float32 and float64"):
        torch.ops.deepmd.tabulate_points(
            table.to(torch.float16), info.to(torch.float16), x.to(torch.float16), False
        )
