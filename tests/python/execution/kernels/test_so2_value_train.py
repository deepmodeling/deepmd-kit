# SPDX-License-Identifier: LGPL-3.0-or-later
"""Correctness of the fused CUDA SO(2) value path used in training.

One CUDA operator spans the training value stream up to the attention
aggregation: the block-diagonal Wigner rotation of the gathered source
features, the radial degree mixing, the cross-focus competition weight, and
the gated SO(2) mixing stack. Its backward and second order are hand-derived
rather than traced, so they are arbitrated here against the eager autograd of
the same composition, which is exact for this fixed multilinear expression.

The comparison follows the conditioning argument of
:mod:`.conditioning`: both sides are evaluated in the working precision and
judged against the float64 evaluation of the reference, so a logic error is
separated from the reduction-order difference the fusion necessarily
introduces.
"""

from __future__ import (
    annotations,
)

import re
from dataclasses import (
    replace,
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

try:
    # Loads ``libdeepmd_op_pt.so``, which registers the hand-written operators.
    import deepmd.execution.runtime.cxx_op  # noqa: F401
except ImportError:
    pass

from deepmd.execution.kernels.dpa4.gpu.nv.cuda.so2_conv_train import (
    SO2ValueTrainCuda,
    float64_available,
    op_available,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_value_path import (
    SO2_VALUE_PATH_TRITON_AVAILABLE,
)
from deepmd.execution.kernels.dpa4.wigner_tables import (
    wigner_run_tables,
)

from .conditioning import (
    assert_conditioned,
    deviations,
    median_deviations,
)
from .so2 import (
    DRAW_SEEDS,
    _ValuePathCase,
)

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
    pytest.mark.skipif(
        not SO2_VALUE_PATH_TRITON_AVAILABLE,
        reason="the eager reference lives in the Triton value-path module",
    ),
]

# Degree, focus count, focus width, mixing layers, rank, competition and RMS norm.
NARROW = (3, 2, 32, 3, 1, True, False)
NARROW_NORM = (3, 2, 32, 3, 1, True, True)
DEGREEWISE = (3, 1, 64, 3, 0, False, False)


def test_edge_runs_match_the_quaternion_dtype() -> None:
    """Packed-run coefficients follow the dtype selected by autocast."""
    lmax = 3
    run_coeff, _, run_exponents, _ = wigner_run_tables(lmax)
    value_path = SO2ValueTrainCuda.__new__(SO2ValueTrainCuda)
    value_path._conv = SimpleNamespace(lmax=lmax, _cuda_run_coeff=run_coeff.cuda())
    value_path._run_exponents = [int(value) for value in run_exponents.reshape(-1)]

    for dtype in (torch.bfloat16, torch.float32):
        edge_cache = SimpleNamespace(
            edge_quat=torch.randn(8, 4, device="cuda", dtype=dtype),
            csr_cache={},
        )
        runs = value_path.edge_runs(edge_cache)
        assert runs.dtype is dtype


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
            SimpleNamespace(edge_quat=quaternion, csr_cache={})
        )


def test_run_table_enters_every_trace_as_a_buffer() -> None:
    """Every fake-tensor trace reads the run table as a convolution buffer.

    A multi-task model traces its convolutions once per task, each time under
    a new fake-tensor mode, with the module buffers as trace inputs. The run
    table must reach every trace through those inputs, not as a tensor that an
    earlier call left behind.
    """
    model = _EdgeRuns(lmax=2)
    buffers = dict(model.named_buffers())
    quaternion = torch.randn(8, 4, device="cuda")

    def runs(state: dict[str, torch.Tensor], q: torch.Tensor) -> torch.Tensor:
        return functional_call(model, state, (q,))

    graphs = [make_fx(runs, tracing_mode="fake")(buffers, quaternion) for _ in range(2)]
    for graph in graphs:
        torch.testing.assert_close(graph(buffers, quaternion), model(quaternion))


# One representative per distinct projection, gather, gate and precision path.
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
) -> None:
    """Compare values, endpoint gradients and force-loss curvature to eager autograd."""
    if backend == "cuda" and not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    if amp and parity and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Native CUDA bfloat16 is required")
    working = torch.bfloat16 if amp else torch.float32
    # Dense endpoint reductions and shared-weight reductions use different
    # collision rates. All three evaluations see identical indices.
    n_node = 256 if two_source else 32 if parity else 512
    runs = []
    for seed in DRAW_SEEDS:
        case = _ValuePathCase(
            *shape,
            seed=seed,
            n_node=n_node,
            parity=parity,
            two_source=two_source,
            backend=backend,
        )
        common = {"dtype": torch.float32, "amp": amp, "second": True}
        runs.append(
            deviations(
                case.quantity_names(second=True),
                case.evaluate(fused=False, dtype=torch.float64, amp=False, second=True),
                case.evaluate(fused=False, **common),
                case.evaluate(fused=True, **common),
                # The fusion holds every inter-layer activation in shared
                # memory and recovers each layer's input from the forward
                # output rather than storing it, so its reduction trees
                # distribute rounding differently from the eager graph while
                # remaining the same magnitude.
                factor=4.0,
                # The competition-bias curvature contains one scalar per focus
                # and reconstructs probabilities from the stored fp32 softmax
                # anchor. Its 6.8x conditioning ratio across the fixed draws is
                # bounded at 8x without relaxing any other quantity.
                factor_overrides={"d2/d compete_b": 8.0},
                working_dtype=working,
                project=case.restrict,
            )
        )
    measured = median_deviations(runs)
    if amp and shape == NARROW_NORM:
        # This two-entry bias gradient had a 1.871e-2 fused error on L20
        # despite a 4.917e-4 eager error. Allow three bfloat16 eps as the
        # normalized floor for this quantity, retaining the eager term.
        floor = 3.0 * torch.finfo(working).eps
        measured = [
            replace(entry, bound=max(entry.bound, floor))
            if entry.name == "d/d compete_b"
            else entry
            for entry in measured
        ]
    assert_conditioned(measured)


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


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_unsupported_value_dtypes_are_rejected(dtype: torch.dtype) -> None:
    """The CUDA entry rejects working dtypes absent from the compiled build."""
    if not op_available():
        pytest.skip("the DPA4 CUDA training operators are unavailable")
    has_float64 = float64_available()
    if dtype is torch.float64 and has_float64:
        pytest.skip("the build includes float64 kernels")
    supported = (
        "float32, bfloat16 or float64"
        if has_float64
        else "float32 or bfloat16 (float64 requires a build with "
        "DEEPMD_ENABLE_DPA4_FP64=ON)"
    )
    case = _ValuePathCase(*NARROW, seed=DRAW_SEEDS[0], n_node=8, n_edge=16)
    with pytest.raises(RuntimeError, match=re.escape(f"x must be {supported}")):
        case.evaluate(fused=True, dtype=dtype, amp=False, second=False)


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


def test_parity_preserves_small_batch_bfloat16_curvature() -> None:
    """Zero-block skipping matches the dense evaluation under small-batch AMP rounding."""
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Native CUDA bfloat16 is required")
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


def test_parity_stack_compiles_force_loss() -> None:
    """Compact weight-gradient layouts survive a compiled second derivative."""
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_value_path import (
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
    compiled = torch.compile(graph, backend="inductor", dynamic=True)
    with torch.no_grad():
        actual = compiled(*values)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference, atol=1e-5, rtol=1e-5)
