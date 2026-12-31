# SPDX-License-Identifier: LGPL-3.0-or-later
"""Quintic spline values and derivatives on array and native execution paths."""

import pytest
import torch
from numpy.polynomial import (
    Polynomial,
)

from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.execution.runtime.cxx_op import (
    has_op,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

_requires_native = pytest.mark.skipif(
    not has_op("tabulate_points", DEVICE),
    reason="Native tabulation is unavailable on the selected device",
)
_requires_gpu = pytest.mark.skipif(
    DEVICE.type != "cuda" or not has_op("tabulate_points", DEVICE),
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


@_requires_native
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_radial_and_angular(dtype: torch.dtype) -> None:
    x = torch.tensor(
        [[0.25, 0.5, 0.75], [1, 1.25, 1.75]],
        dtype=dtype,
        device=DEVICE,
        requires_grad=True,
    )
    table, info, expected = _spline(x, 8)
    radial = torch.ops.deepmd.tabulate_points(table, info, x.flatten(), False)
    _check(radial, expected.flatten(0, 1), x)

    # SE-T differentiates the spline argument and the angular prefactor
    # separately. Pointwise tabulation retains each pair without a prefactor.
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
    angular = torch.ops.deepmd.tabulate_points(table, info, points.flatten(), True)
    _check(angular, values.reshape(-1, 4), points)

    # Empty atom and pair axes must remain valid through forward and backward.
    for shape in ((0, 0, 0), (2, 0, 3)):
        nloc, ni, nj = shape
        empty_x = torch.empty(
            (nloc, ni * nj), dtype=dtype, device=DEVICE, requires_grad=True
        )
        empty_w = torch.empty(shape, dtype=dtype, device=DEVICE, requires_grad=True)
        out = torch.ops.deepmd.tabulate_fusion_se_t(table, info, empty_x, empty_w, 4)[0]
        ref = (
            (empty_x.view(nloc, ni, nj, 1) * empty_w[..., None])
            .sum((1, 2))
            .expand(nloc, 4)
        )
        _check(out, ref, empty_x, empty_w)


@pytest.mark.parametrize("native", [False, pytest.param(True, marks=_requires_native)])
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
        device=DEVICE,
    )
    table = torch.nn.functional.pad(table, (0, 4))
    x_lo = torch.nextafter(lo, -end).to(DEVICE)
    x_hi = torch.nextafter(hi, lo).to(DEVICE)
    for angular in (True, False):
        if angular:
            points = torch.stack((x_lo, x_hi)).requires_grad_()
            expected = torch.stack(
                (10.0 + 2.0 * (points[0] + end.to(DEVICE)), 30.0 + 4.0 * points[1])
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
    upper, end, stride = info[1:4].to(device=DEVICE, dtype=torch.float64)
    x = torch.stack((upper - 1e-9, end + 1e-9)).view(1, 2).requires_grad_()
    slopes = torch.arange(1, 7, device=DEVICE, dtype=torch.float32, requires_grad=True)
    table = torch.nn.functional.pad(slopes[:, None], (1, 4))
    expected = torch.stack(
        (
            slopes[2] * (x[0, 0] - 2 * stride),
            slopes[5] * (x[0, 1] - (upper + 2 * stride)),
        )
    ).view(1, 2, 1)
    _check(tabulate_points([table], [info], x.flatten()), expected[0], x, slopes)


@pytest.mark.parametrize("native", [False, pytest.param(True, marks=_requires_native)])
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
        device=DEVICE,
    )
    table = storage[:2]
    for end in (1.0, 0.5):
        info = torch.tensor([0, 1, end, 0.5, 1], dtype=dtype, device="cpu")
        x = torch.tensor(
            [[end - 0.25, end, end + 0.75]],
            dtype=dtype,
            device=DEVICE,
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


@_requires_native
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


@_requires_native
def test_strided_input() -> None:
    table = torch.zeros((1, 6), dtype=torch.float64, device=DEVICE)
    info = torch.tensor([0, 1, 1, 1, 1], dtype=table.dtype, device="cpu")
    with pytest.raises(RuntimeError, match="points must be contiguous"):
        torch.ops.deepmd.tabulate_points(table, info, table[0, ::2], False)


@_requires_gpu
def test_table_device() -> None:
    """Only the interpolation bounds reside on the host for GPU tables."""
    table = torch.zeros((3, 6), dtype=torch.float64, device="cuda")
    info = torch.tensor([0, 1, 1, 1, 1], dtype=table.dtype, device="cpu")
    x = table.new_zeros(1, 1)
    basis = table.new_zeros(1, 1, 4)
    for weights, points in ((table.cpu(), x), (table, x.cpu())):
        with pytest.raises(RuntimeError, match="points must be on the same device"):
            torch.ops.deepmd.tabulate_points(weights, info, points.flatten(), False)
    with pytest.raises(RuntimeError, match="table_info must be on the CPU"):
        torch.ops.deepmd.tabulate_points(table, info.cuda(), x.flatten(), False)
    with pytest.raises(RuntimeError, match="two_embed must be on the same device"):
        torch.ops.deepmd.tabulate_fusion_se_atten(
            table, info, x, basis, x.cpu(), 1, True
        )
    with pytest.raises(RuntimeError, match="em_x must be on the same device"):
        torch.ops.deepmd.tabulate_fusion_se_t(table, info, x.cpu(), x.view(1, 1, 1), 1)


_KINDS = ("radial", "angular", "se_a", "se_atten", "se_t")


def _tabulate(x: torch.Tensor, kind: str, width: int) -> torch.Tensor:
    outer = 2 if kind == "radial" else 1
    rows = 3 if kind in ("angular", "se_t") else 2
    info = torch.tensor([0, 1, outer, 1, 1], dtype=x.dtype, device="cpu")
    if kind in ("radial", "angular"):
        table = x.new_zeros(rows, 6 * width)
        table[:, 1::6] = 1
        return torch.ops.deepmd.tabulate_points(
            table, info, x.flatten(), kind == "angular"
        )
    table = x.new_zeros(rows, 6 * max(1, width))
    op = getattr(torch.ops.deepmd, f"tabulate_fusion_{kind}")
    if kind == "se_t":
        return op(table, info, x, x.view(1, 1, 1), width)[0]
    basis = x.new_ones(1, 1, 4)
    if kind == "se_a":
        return op(table, info, x, basis, width)[0]
    gate = x.new_zeros(1, max(1, width))
    return op(table, info, x, basis, gate, width, True)[0]


@_requires_gpu
@pytest.mark.parametrize("kind", _KINDS)
def test_launch_width(kind: str) -> None:
    """Pointwise splines span blocks narrower than their output vectors."""
    x = torch.zeros((1, 1), device="cuda", dtype=torch.float64, requires_grad=True)
    pointwise = kind in ("radial", "angular")
    limit = "last_layer_size must be between 1 and 1024"
    positive = "last_layer_size must be positive"
    message = positive if pointwise else limit
    for width in (0,) if pointwise else (-1, 0):
        with pytest.raises(RuntimeError, match=message):
            _tabulate(x, kind, width)

    if pointwise:
        points = x.new_tensor([0.2, 0.75, 1.25], requires_grad=True)
        angular = kind == "angular"
        table, info, expected = _spline(points, 1025, angular=angular)
        y = torch.ops.deepmd.tabulate_points(table, info, points, angular)
        _check(y, expected, points)
    else:
        with pytest.raises(RuntimeError, match=limit):
            _tabulate(x, kind, 1025)


@_requires_native
@pytest.mark.parametrize("kind", _KINDS)
def test_saved_operands_are_validated_in_both_backward_passes(kind: str) -> None:
    """Saved tensor hooks must preserve table dimensions and operand devices."""
    # A radial lookup at 1.5 reads the second interval. A shorter leading view
    # still owns the same storage, so unchecked indexing would silently succeed.
    value = 1.5 if kind == "radial" else 0.0
    x = torch.full(
        (1, 1), value, device=DEVICE, dtype=torch.float64, requires_grad=True
    )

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
    ]
    if kind == "radial":
        cases.append((shrink, "table rows"))
        if x.is_cuda:
            cases.append((offload, "points must be on the same device"))
    for pack, message in cases:
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            y = _tabulate(x, kind, 2)
        with pytest.raises(RuntimeError, match=message):
            torch.autograd.grad(y.sum(), x)
        y = _tabulate(x, kind, 2)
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
    storage = torch.zeros((required + 1, 6), dtype=dtype, device=DEVICE)
    storage[:required, 0] = 2.0
    storage[required, 0] = 12345.0
    storage[required, 1] = 789.0
    x = torch.tensor([bounds[2]], dtype=dtype, device=DEVICE, requires_grad=True)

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
    if angular:
        with pytest.raises(RuntimeError, match="rows for table_info"):
            torch.ops.deepmd.tabulate_fusion_se_t(
                truncated, info, x.view(1, 1), x.new_ones(1, 1, 1), 1
            )
    else:
        basis = x.new_ones(1, 1, 4)
        with pytest.raises(RuntimeError, match="rows for table_info"):
            torch.ops.deepmd.tabulate_fusion_se_a(
                truncated, info, x.view(1, 1), basis, 1
            )
        with pytest.raises(RuntimeError, match="rows for table_info"):
            torch.ops.deepmd.tabulate_fusion_se_atten(
                truncated, info, x.view(1, 1), basis, x.new_zeros(1, 1), 1, True
            )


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
    storage = torch.zeros((rows + 1, 6), dtype=orig, device=DEVICE)
    storage[:rows, 0] = 2.0
    storage[rows, 0] = 12345.0
    storage[rows, 1] = 789.0
    table = storage[:rows]
    x = torch.tensor([info[2].item()], dtype=orig, device=DEVICE, requires_grad=True)

    y = torch.ops.deepmd.tabulate_points(table, info, x, angular)
    _check(y, 2.0 + 0.0 * x.unsqueeze(-1), x)

    cast_storage = storage.to(cast)
    cast_table = cast_storage[:rows]
    cast_info = info.to(cast)
    cast_x = x.detach().to(cast).requires_grad_()
    with pytest.raises(RuntimeError, match="rows for table_info"):
        torch.ops.deepmd.tabulate_points(cast_table, cast_info, cast_x, angular)


@_requires_native
def test_invalid_metadata_and_dtype_mismatch() -> None:
    """Reject non-finite bounds, invalid intervals, and mismatched operand dtypes."""
    table = torch.zeros((4, 6), dtype=torch.float64, device=DEVICE)
    info = torch.tensor([0.0, 1.0, 2.0, 0.5, 1.0], dtype=torch.float64, device="cpu")
    x = torch.tensor([0.5], dtype=torch.float64, device=DEVICE)

    # Empty center axes still require a representable neighbor stride.
    with pytest.raises(RuntimeError, match="32-bit"):
        torch.ops.deepmd.tabulate_fusion_se_a(
            table, info, x.new_empty(0, 2**31), x.new_empty(0, 2**31, 4), 1
        )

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
