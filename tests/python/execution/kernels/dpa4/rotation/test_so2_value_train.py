# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare fused SO(2) rotation, radial mixing, competition and gating with
eager autograd through second order. See :mod:`.conditioning` for error bounds.
"""

from __future__ import (
    annotations,
)

from types import (
    SimpleNamespace,
)

import pytest
import torch
from torch.func import (
    functional_call,
)
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.execution.kernels.device.nv.dpa4.cuda.so2_value import (
    SO2ValueTrainCuda,
    float64_available,
    op_available,
)
from deepmd.execution.kernels.device.nv.launch.policy import (
    triton_available,
)
from deepmd.execution.runtime.target import (
    backend_device,
    backend_device_type,
    is_nvidia,
)
from tests.python.execution.kernels.dpa4.rotation.so2 import (
    _ValuePathCase,
)
from tests.python.execution.kernels.probes.conditioning import (
    DRAW_SEEDS,
    assert_conditioned,
    deviations,
)

pytestmark = [
    pytest.mark.usefixtures("kernel_device"),
    pytest.mark.skipif(
        not is_nvidia(backend_device_type()), reason="Requires an NVIDIA GPU"
    ),
]

# Degree, focus count, focus width, mixing layers, rank, competition and RMS norm.
NARROW = (3, 2, 32, 3, 1, True, False)
NARROW_NORM = (3, 2, 32, 3, 1, True, True)
DEGREEWISE = (3, 1, 64, 3, 0, False, False)


class _EdgeRuns(torch.nn.Module):
    """A convolution stand-in with the CUDA value path bound to it."""

    def __init__(self, lmax: int) -> None:
        super().__init__()
        self.conv = torch.nn.Module()
        self.conv.lmax = lmax
        self.conv.weight = torch.nn.Parameter(torch.zeros(1, device="cuda"))
        self.value_path = SO2ValueTrainCuda(self.conv)

    def forward(self, quaternion: torch.Tensor) -> torch.Tensor:
        return self.value_path.edge_runs(
            SimpleNamespace(edge_quat=quaternion, wigner_runs={})
        )


@pytest.mark.cuda_ci
@pytest.mark.usefixtures("native_bf16")
def test_edge_runs_match_the_quaternion_dtype() -> None:
    """Autocast preserves the quaternion precision of packed rotations."""
    model = _EdgeRuns(lmax=3)
    generator = torch.Generator(device="cuda").manual_seed(193)
    for dtype in (torch.bfloat16, torch.float32):
        q = torch.randn(8, 4, device="cuda", dtype=dtype, generator=generator)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual = model(q)
        assert actual.dtype is dtype
        torch.testing.assert_close(actual, model(q), atol=0, rtol=0)


@pytest.mark.cuda_ci
def test_run_table_enters_every_trace_as_a_buffer() -> None:
    """Every fake-tensor trace reads the run table as a convolution buffer.

    A multi-task model traces its convolutions once per task, each time under
    a new fake-tensor mode, with the module buffers as trace inputs. The run
    table must reach every trace through those inputs, not as a tensor that an
    earlier call left behind.
    """
    model = _EdgeRuns(lmax=2)
    buffers = dict(model.named_buffers())
    generator = torch.Generator(device="cuda").manual_seed(325)
    quaternion = torch.randn(8, 4, device="cuda", generator=generator)

    def runs(state: dict[str, torch.Tensor], q: torch.Tensor) -> torch.Tensor:
        return functional_call(model, state, (q,))

    graphs = [make_fx(runs, tracing_mode="fake")(buffers, quaternion) for _ in range(2)]
    replacement = {name: value * 0.5 for name, value in buffers.items()}
    expected = runs(replacement, quaternion)
    assert not torch.equal(expected, model(quaternion))
    for graph in graphs:
        torch.testing.assert_close(graph(replacement, quaternion), expected)


# One representative per distinct projection, gather, gate and precision path.
@pytest.mark.cuda_ci
@pytest.mark.parametrize(
    ("shape", "backend", "amp", "parity", "two_source"),
    [
        (NARROW, "cuda", False, False, False),
        (NARROW_NORM, "cuda", True, False, False),
        (DEGREEWISE, "cuda", False, False, False),
        ((5, 2, 64, 4, 2, True, False), "cuda", True, False, False),
        ((6, 2, 96, 4, 1, True, False), "cuda", False, False, False),
        ((6, 4, 96, 4, 4, True, False), "cuda", True, False, False),
        ((6, 3, 128, 4, 4, True, True), "cuda", True, False, False),
        ((1, 1, 32, 3, 0, False, False), "triton", True, True, False),
        ((2, 2, 32, 3, 1, True, True), "cuda", True, True, False),
        ((2, 2, 32, 3, 1, True, True), "triton", False, True, False),
        ((4, 2, 64, 4, 2, True, False), "cuda", False, True, False),
        ((1, 1, 32, 2, 1, False, False), "cuda", False, False, True),
        ((2, 1, 32, 2, 1, False, False), "cuda", True, True, True),
        ((3, 1, 32, 2, 2, False, False), "cuda", False, False, True),
        ((2, 1, 32, 2, 1, False, False), "triton", False, False, True),
        ((3, 1, 32, 2, 2, False, False), "triton", False, True, True),
    ],
)
def test_value_path_matches_eager_conditioning(
    shape: tuple[int, int, int, int, int, bool, bool],
    backend: str,
    amp: bool,
    parity: bool,
    two_source: bool,
    request: pytest.FixtureRequest,
) -> None:
    """Compare values, endpoint gradients and force-loss curvature to eager autograd."""
    if backend == "triton" and not triton_available(backend_device()):
        pytest.skip("Requires Triton")
    if backend == "cuda" and not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    if amp:
        request.getfixturevalue("native_bf16")
    working = torch.bfloat16 if amp else torch.float32
    # Dense endpoint reductions and shared-weight reductions use different
    # collision rates. All three evaluations see identical indices.
    n_node = 256 if two_source else 32 if parity else 512
    for seed in DRAW_SEEDS:
        case = _ValuePathCase(
            *shape,
            seed=seed,
            n_node=n_node,
            parity=parity,
            two_source=two_source,
            backend=backend,
        )
        # Each path sees identical representable inputs and cotangents.
        case.operands = tuple(value.to(working) for value in case.operands)
        case.cotangent = case.cotangent.to(working)
        case.second_cotangents = tuple(
            (slot, value.to(working)) for slot, value in case.second_cotangents
        )
        common = {"dtype": torch.float32, "amp": amp, "second": True}
        fused = case.evaluate(fused=True, **common)
        # Differentiate one bias per edge in the two reference calculations.
        # Tying these leaves sums their gradients at both derivative orders.
        case.operands = tuple(
            value.expand(case.n_edge, -1) if name == "compete_b" else value
            for name, value in zip(case.leaf_names, case.operands, strict=True)
        )
        assert_conditioned(
            deviations(
                case.quantity_names(second=True),
                case.evaluate(fused=False, dtype=torch.float64, amp=False, second=True),
                case.evaluate(fused=False, **common),
                fused,
                factor=4.0,
                sum_rows=("d/d compete_b", "d2/d compete_b"),
                working_dtype=working,
                project=case.restrict,
            ),
            seed=seed,
        )


@pytest.mark.cuda_ci
@pytest.mark.parametrize(
    ("shape", "two_source", "parity"),
    [
        (NARROW, False, False),
        (NARROW_NORM, False, False),
        ((1, 1, 32, 2, 1, False, False), True, False),
        ((3, 1, 32, 2, 2, False, False), True, True),
    ],
)
def test_float64_agrees_with_eager_to_reduction_order(
    shape: tuple[int, int, int, int, int, bool, bool], two_source: bool, parity: bool
) -> None:
    """Double precision exposes dropped gradients and lower-precision intermediates."""
    if not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    if not float64_available():
        pytest.skip("the build omits the float64 kernels (DEEPMD_ENABLE_DPA4_FP64)")
    case = _ValuePathCase(
        *shape,
        seed=DRAW_SEEDS[0],
        n_node=128 if two_source else 512,
        two_source=two_source,
        parity=parity,
    )
    common = {"dtype": torch.float64, "amp": False, "second": True}
    reference = case.evaluate(fused=False, **common)
    fused = case.evaluate(fused=True, **common)
    for name, truth, got in zip(
        case.quantity_names(second=True), reference, fused, strict=True
    ):
        truth, got = case.restrict(name, truth), case.restrict(name, got)
        scale = truth.abs().max().clamp_min(1.0).item()
        error = (got - truth).abs().max().item() / scale
        assert error <= 1e-12, f"{name}: float64 disagreement {error:.3e}"


@pytest.mark.parametrize(
    ("dtype", "has_float64"),
    [
        pytest.param(
            torch.float16, False, id="fp16", marks=pytest.mark.cuda_default_ci
        ),
        pytest.param(
            torch.float64, False, id="fp64", marks=pytest.mark.cuda_default_ci
        ),
        pytest.param(torch.float16, True, id="fp16-wide", marks=pytest.mark.cuda_ci),
    ],
)
def test_unsupported_value_dtypes_are_rejected(
    dtype: torch.dtype, has_float64: bool
) -> None:
    """The CUDA entry rejects working dtypes absent from the compiled build."""
    if not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    if float64_available() is not has_float64:
        pytest.skip("The loaded library targets a different set of SO(2) dtypes")
    case = _ValuePathCase(*NARROW, seed=DRAW_SEEDS[0], n_node=8, n_edge=16)
    with pytest.raises(RuntimeError, match=r"x must be .*float32.*bfloat16") as exc:
        case.evaluate(fused=True, dtype=dtype, amp=False, second=False)
    if has_float64:
        assert "float64" in str(exc.value)
    else:
        assert "DEEPMD_ENABLE_DPA4_FP64=ON" in str(exc.value)


@pytest.mark.cuda_ci
@pytest.mark.parametrize(
    "shape", [NARROW, DEGREEWISE], ids=["ranked_competition", "degreewise"]
)
def test_zero_edge_matches_eager_through_second_order(
    shape: tuple[int, int, int, int, int, bool, bool],
) -> None:
    """An empty graph preserves every forward, gradient and curvature shape."""
    if not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    case = _ValuePathCase(*shape, seed=DRAW_SEEDS[0], n_edge=0)
    common = {"dtype": torch.float32, "amp": False, "second": True}
    reference = case.evaluate(fused=False, **common)
    fused = case.evaluate(fused=True, **common)
    for name, truth, got in zip(
        case.quantity_names(second=True), reference, fused, strict=True
    ):
        assert got.shape == truth.shape, name
        torch.testing.assert_close(got, truth, atol=0.0, rtol=0.0)


@pytest.mark.cuda_ci
@pytest.mark.usefixtures("native_bf16")
def test_parity_preserves_small_batch_bfloat16_curvature() -> None:
    """Zero-block skipping matches the dense evaluation under small-batch AMP rounding."""
    if not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    for seed in DRAW_SEEDS:
        case = _ValuePathCase(
            2, 2, 32, 3, 1, True, True, seed=seed, n_node=32, n_edge=96, parity=True
        )
        gold = case.evaluate(fused=False, dtype=torch.float64, amp=False, second=True)
        dense = case.evaluate(
            fused=True, dtype=torch.float32, amp=True, second=True, dense_zero=True
        )
        compact = case.evaluate(fused=True, dtype=torch.float32, amp=True, second=True)
        for name, truth, full, skipped in zip(
            case.quantity_names(second=True), gold, dense, compact, strict=True
        ):
            scale = case.restrict(name, truth).abs().max().clamp_min(1.0)
            difference = (
                case.restrict(name, full.double() - skipped.double()).abs().max()
            )
            assert difference / scale <= torch.finfo(torch.bfloat16).eps, name


@pytest.mark.cuda_ci
@pytest.mark.usefixtures("triton_device")
def test_parity_stack_compiles_force_loss() -> None:
    """Compact weight-gradient layouts survive a compiled second derivative."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_stack import (
        _mixing_stack_op,
    )

    generator = torch.Generator(device="cuda").manual_seed(191)
    lmax, channels, focuses, edges = 2, 32, 2, 48
    m0, m1 = (lmax + 1) * channels, lmax * channels
    row = m0 + 2 * m1
    alpha = torch.ones(edges, focuses, device="cuda")
    shapes = [
        (focuses, edges, row),
        (3, focuses, m0, m0),
        (3, focuses, m1, m1),
        (2, focuses, channels, m1),
    ]
    values = tuple(
        (0.03 * torch.randn(shape, device="cuda", generator=generator)).requires_grad_(
            True
        )
        for shape in shapes
    )

    values = (*values, alpha)

    def force_loss(
        u: torch.Tensor,
        w0: torch.Tensor,
        w1: torch.Tensor,
        gate: torch.Tensor,
        alpha: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        output = _mixing_stack_op(u, alpha, w0, w1, gate, lmax, channels, False)[0]
        (first,) = torch.autograd.grad(output.sum(), u, create_graph=True)
        second = torch.autograd.grad(first.square().sum(), (w0, w1, gate))
        return (output, first, *second)

    expected = force_loss(*values)
    graph = make_fx(force_loss, tracing_mode="symbolic")(*values)
    compiled = torch.compile(graph, backend="inductor", dynamic=True, fullgraph=True)
    with torch.no_grad():
        actual = compiled(*values)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference, atol=1e-5, rtol=1e-5)


@pytest.mark.cuda_ci
@pytest.mark.usefixtures("native_bf16")
@pytest.mark.parametrize("channels", [32, 64])
def test_bfloat16_projection_and_reduction_boundaries(channels: int) -> None:
    """A projection rounds before reuse, a shared derivative after reduction."""
    if not op_available():
        pytest.skip("Requires the CUDA value path")
    from deepmd.execution.kernels.device.nv.dpa4.cuda.so2_value import (
        _value_train_op,
    )
    from deepmd.execution.kernels.dpa4.topology import (
        edge_csr,
    )

    c = channels
    delta = 2**-9
    with torch.device("cuda"):
        src = torch.arange(3)
        x = torch.zeros(3, 4, c, dtype=torch.bfloat16)
        runs = x.new_zeros(3, 10)
        runs[:, [0, 2, 4, 9]] = 1
        kc = x.new_zeros(3, 5)
        kc[:, [0, 3, 4]] = 1
        basis = x.new_ones(1, c)
        w0 = x.new_zeros(2, 1, 2 * c, 2 * c)
        w1 = x.new_zeros(2, 1, c, c)
        gate = x.new_zeros(1, 1, c, c)
        g = x.new_zeros(3, 1, 4 * c)

        # The two order signs and the two edge contributions to the basis
        # each give 512 * (1 + delta) - 512 = 1.
        x[:2, 1, 0] = x.new_tensor([1, delta])
        x[0, 3, 0] = -1
        g[:2, 0, [2 * c, 3 * c]] = 512
        x[:2, 0, 1] = 1
        kc[0, 1] = delta
        kc[1, 0] = -1
        g[:2, 0, [1, c + 1]] = 512

        # The gate sees (1 + delta, 1) rounded to (1, 1). Its logit is
        # zero, so the identity projection with a residual has slope 1.5.
        x[2, 0, 2:4] = x.new_tensor([1, delta])
        x[2, 2, 2] = 1
        w0[0, 0, 2, 2:4] = 1
        w0[0, 0, 3, 2] = w0[0, 0, c + 2, c + 2] = 1
        gate[0, 0, 2:4, 2] = x.new_tensor([512, -512])
        g[2, 0, c + 2] = 1

        # The two terms of the mixed gate derivative give the same
        # cancellation, with sigmoid'(0) = 1/4.
        x[:2, 0, 4] = x.new_tensor([1, -delta])
        x[0, 2, 4] = -1
        w0[0, 0, 4, 4] = w0[0, 0, c + 4, c + 4] = 1
        g[:2, 0, c + 4] = 2048
        direction = x.clone()
        direction[:2, 0, 4] = x.new_tensor([1, -1])
        direction[:2, 2, 4] = 1

        out, *_ = _value_train_op(
            x.requires_grad_(),
            src,
            *edge_csr(src, 3),
            runs,
            kc,
            basis.requires_grad_(),
            None,
            None,
            None,
            w0.requires_grad_(),
            w1.requires_grad_(),
            gate.requires_grad_(),
            1,
            1,
            1,
            False,
            1.0,
            0.0,
            0.0,
        )
        # Force training first differentiates geometry alone. The basis
        # and mixing weights must remain independently differentiable.
        (dx,) = torch.autograd.grad(out, x, g, create_graph=True)
        (db,) = torch.autograd.grad(out, basis, g, retain_graph=True)
        dw0, dw1 = torch.autograd.grad(out, (w0, w1), g, retain_graph=True)
        hw1, hb, hg = torch.autograd.grad(dx, (w1, basis, gate), direction)
    assert out[2, 0, c + 2] == dx[2, 2, 2] == 1.5
    assert dw0[0, 0, c + 2, c + 2] == 0.5
    assert dw1[1, 0, 0, 0] == hw1[1, 0, 0, 0] == 1
    assert db[0, 1] == hb[0, 1] == hg[0, 0, 4, 4] == 1


@pytest.mark.cuda_ci
@pytest.mark.usefixtures("native_bf16")
@pytest.mark.parametrize("channels", [32, 64])
@pytest.mark.parametrize(
    ("temperature", "smoothing"), [(1.0, 0.02), (0.01, 0.0), (0.01, 0.02)]
)
def test_bfloat16_residual_and_competition_gradients(
    channels: int, temperature: float, smoothing: float
) -> None:
    """Subtraction and division of rounded outputs lose distinct derivatives."""
    if not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    from deepmd.execution.kernels.device.nv.dpa4.cuda.so2_value import (
        _value_train_op,
    )
    from deepmd.execution.kernels.dpa4.topology import (
        edge_csr,
    )

    c = channels
    with torch.device("cuda"):
        src = torch.arange(2)
        x = torch.zeros(2, 4, 4 * c, dtype=torch.bfloat16)[..., ::2]
        runs = x.new_zeros(2, 10)
        runs[:, 2] = 1
        w = x.new_zeros(3, 2, 2 * c, 2 * c)
        # The middle residual maps u to u + (1 - u) at focus zero. The
        # first row carries a difference smaller than the BF16 spacing at one.
        x[:, 2, 1] = 1
        x[0, 2, 0] = 2**-10
        w[1, 0, c, c] = -2
        w[1, 0, c + 1, c] = 2
        # At focus one two distinct values round to the same scaled value.
        x[0, 2, c : c + 2] = x.new_tensor([1.3828125, 1.390625])
        bias = torch.tensor(
            [0.0, -1.5] if temperature < 1 else [-1.0, 0.0], requires_grad=True
        )
        out, *_ = _value_train_op(
            x.requires_grad_(),
            src,
            *edge_csr(src, 2),
            runs,
            x.new_ones(2, 2, 2 * c),
            x.new_empty(1),
            x.new_zeros(c, 2),
            bias,
            None,
            w.requires_grad_(),
            torch.zeros_like(w),
            x.new_zeros(2, 2, c, c),
            1,
            2,
            0,
            True,
            temperature,
            smoothing,
            0.0,
        )
        g = torch.zeros_like(out)
        g[:, 0, c] = x.new_tensor([1024, -1024])
        g[0, 0, c + 1] = 1
        g[0, 1, c : c + 2] = x.new_tensor([-256, 256])
        dx, dw, db = torch.autograd.grad(out, (x, w, bias), g, create_graph=True)
        (mixed,) = torch.autograd.grad(dx[0, 2, c], bias)

    p, q = (bias.detach() / temperature).softmax(0)
    alpha = (1 - smoothing) * p + smoothing / 2
    derivative = (1 - smoothing) * p * q / temperature
    torch.testing.assert_close(dw[1, 0, c, c], (alpha / 2).bfloat16())
    # The two unscaled row contractions sum to 1 and 2 respectively.
    expected = torch.stack((-derivative, derivative)).bfloat16().float()
    torch.testing.assert_close(db, expected)
    torch.testing.assert_close(mixed, -256 * expected)


@pytest.mark.cuda_ci
@pytest.mark.usefixtures("native_bf16")
@pytest.mark.parametrize("channels", [32, 64])
def test_bfloat16_competition_cancellation(channels: int) -> None:
    """Accumulate the scalar residual and head derivatives before rounding."""
    if not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    case = _ValuePathCase(1, 2, channels, 2, 0, True, False, seed=1, n_node=1, n_edge=1)
    for operand in case.operands:
        operand.zero_()
    x, wigner, radial, _, weight, bias, *_ = case.operands
    x[0, 0, 0] = wigner[0, 0, 0] = radial[0, 0, 0] = 1
    # Both logits vanish. The two terms of the input gradient are
    # 1/2 and -(1 - smoothing) * (131/64) / 4, which cancel in BF16.
    weight[0, 0] = -131 / 64
    bias[0] = 131 / 64
    case.cotangent.zero_()[0, 0, 0] = 1
    case.second_cotangents = ((0, x),)
    reference = case.evaluate(fused=False, dtype=torch.float64, amp=False, second=True)
    actual = case.evaluate(fused=True, dtype=torch.float32, amp=True, second=True)
    names = case.quantity_names(second=True)
    for name in ("d/d x", "d2/d compete_w"):
        i = names.index(name)
        torch.testing.assert_close(actual[i], reference[i].bfloat16().double())
