# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import pytest
import torch

from deepmd.execution.kernels.device.nv.dpa4.triton.attention.segment_softmax import (
    _segment_softmax_reference,
    segment_softmax,
)
from deepmd.execution.kernels.dpa4.topology import (
    edge_csr,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)
from tests.python.execution.kernels.probes.conditioning import (
    DRAW_SEEDS,
    assert_conditioned,
    deviations,
)


def test_segment_envelope_gated_softmax_tiny_envelope_derivatives() -> None:
    """Near-cutoff FP32 envelopes retain exact first and second derivatives."""
    import math

    import torch

    from deepmd.dpmodel.descriptor.dpa4.convolution.attention import (
        segment_envelope_gated_softmax,
    )

    dst = torch.tensor([0], dtype=torch.int64)
    z_raw = torch.tensor([[math.log(math.e - 1.0)]], dtype=torch.float32)
    for logit_val in (0.0, 2.0):
        for env_val in (1e-20, 3.62e-24, 8.84e-28):
            env = torch.tensor([env_val], dtype=torch.float32, requires_grad=True)
            logits = torch.tensor(
                [[[logit_val]]], dtype=torch.float32, requires_grad=True
            )
            alpha = segment_envelope_gated_softmax(logits, env, dst, 1, z_raw, eps=1e-7)
            g1_e, g1_l = torch.autograd.grad(
                alpha.sum(), (env, logits), create_graph=True
            )
            (g2_e,) = torch.autograd.grad(g1_e.sum() + g1_l.sum(), env)

            env64 = torch.tensor([env_val], dtype=torch.float64, requires_grad=True)
            log64 = torch.tensor(
                [[[logit_val]]], dtype=torch.float64, requires_grad=True
            )
            a64 = segment_envelope_gated_softmax(
                log64, env64, dst, 1, z_raw.double(), eps=1e-7
            )
            r1_e, r1_l = torch.autograd.grad(
                a64.sum(), (env64, log64), create_graph=True
            )
            (r2_e,) = torch.autograd.grad(r1_e.sum() + r1_l.sum(), env64)
            torch.testing.assert_close(g1_e.double(), r1_e, rtol=1e-5, atol=0)
            torch.testing.assert_close(g2_e.double(), r2_e, rtol=1e-5, atol=0)

    # Muted edges keep zero weight and zero finite derivatives.
    zero_env = torch.tensor([0.0], dtype=torch.float32, requires_grad=True)
    logits = torch.tensor([[[1.0]]], dtype=torch.float32, requires_grad=True)
    alpha0 = segment_envelope_gated_softmax(logits, zero_env, dst, 1, z_raw, eps=1e-7)
    (g1_0,) = torch.autograd.grad(alpha0.sum(), zero_env, create_graph=True)
    (g2_0,) = torch.autograd.grad(g1_0.sum(), zero_env)
    assert alpha0.item() == 0.0 and g1_0.item() == 0.0 and g2_0.item() == 0.0

    # Compiled tracing preserves the shift stop-gradient in both the dpmodel
    # path and the Triton reference fallback so scatter_reduce stays out of
    # compiled first- and second-order graphs.
    from deepmd.execution.compile.capture import (
        TensorProgram,
    )
    from deepmd.execution.kernels.device.nv.dpa4.triton.attention.segment_softmax import (
        _segment_softmax_reference,
    )

    dst2 = torch.tensor([0, 0], dtype=torch.int64)
    z_low = torch.tensor([[-5.0]], dtype=torch.float32, requires_grad=True)
    env2 = torch.tensor([1e-17, 1e-18], dtype=torch.float32, requires_grad=True)
    log2 = torch.tensor([[[80.0]], [[70.0]]], dtype=torch.float32, requires_grad=True)

    def traced_dpmodel(
        lg: torch.Tensor, ev: torch.Tensor, zr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = segment_envelope_gated_softmax(lg, ev, dst2, 1, zr, eps=1e-7)
        ge, gl = torch.autograd.grad(alpha.sum(), (ev, lg), create_graph=True)
        return alpha, ge, gl

    def traced_triton_ref(
        lg: torch.Tensor, ev: torch.Tensor, zr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        null_logit = torch.log(torch.nn.functional.softplus(zr).reshape(1) + 1e-7)
        alpha, _ = _segment_softmax_reference(lg.reshape(2, 1), ev, null_logit, dst2, 1)
        ge, gl = torch.autograd.grad(alpha.sum(), (ev, lg), create_graph=True)
        return alpha, ge, gl

    def identity_compiler(
        graph: torch.fx.GraphModule,
        /,
        *,
        device: torch.device,
        training: bool,
        direction_arg: int | None,
    ) -> torch.fx.GraphModule:
        return graph

    for fn in (traced_dpmodel, traced_triton_ref):
        diff_graph = TensorProgram(fn, (log2, env2, z_low), joint=False).compile(
            identity_compiler,
            device=log2.device,
            training=True,
        )
        assert any(
            n.op == "call_function" and n.target is torch.ops.aten.detach.default
            for n in diff_graph.graph.nodes
        )
        _, ge_e, gl_e = fn(log2, env2, z_low)
        _, ge_c, gl_c = diff_graph(log2, env2, z_low)
        g2_e = torch.autograd.grad(ge_e.sum() + gl_e.sum(), (env2, z_low))
        g2_c = torch.autograd.grad(ge_c.sum() + gl_c.sum(), (env2, z_low))
        torch.testing.assert_close(g2_c, g2_e, rtol=0, atol=0)


# ``(n_node, n_edge, n_channel)``: the deployed attention widths are one or two
# focus streams times one to eight heads. The edge counts cover a dense
# neighbourhood, a sparse one, and the single-node degenerate segment.
SOFTMAX_SHAPES = [
    (128, 2048, 2),
    (512, 4096, 8),
    (64, 512, 16),
    (1, 96, 4),
]


class _SegmentSoftmaxCase:
    """One segment layout with operands shared by every evaluation of it.

    ``seed`` selects the draw, so a comparison can be repeated over
    independent operands.
    """

    def __init__(
        self,
        n_node: int,
        n_edge: int,
        n_channel: int,
        *,
        seed: int,
        muted_fraction: float = 0.15,
    ) -> None:
        device = torch.device("cuda")
        generator = torch.Generator(device=device).manual_seed(seed)
        self.n_node, self.n_edge = n_node, n_edge
        draw = {"device": device, "generator": generator}
        self.dst = torch.randint(0, n_node, (n_edge,), **draw)
        # Both references evaluate the same representable operands.
        draw["dtype"] = torch.float32
        self.logits = torch.randn(n_edge, n_channel, **draw)
        envelope = torch.rand(n_edge, **draw)
        # A muted edge (non-positive envelope) must leave the normalization
        # entirely, not merely be scaled to zero afterwards; the frozen-zone
        # invariance of the model depends on it.
        muted = torch.rand(n_edge, **draw) < muted_fraction
        self.envelope = envelope.masked_fill(muted, 0.0)
        self.null_logit = torch.randn(n_channel, **draw)
        self.cotangent = torch.randn(self.logits.shape, **draw)
        self.second_cotangents = tuple(
            torch.randn(value.shape, **draw)
            for value in (self.logits, self.envelope, self.null_logit)
        )

        self.csr = edge_csr(self.dst, n_node)

    @staticmethod
    def quantity_names() -> list[str]:
        """Labels of every quantity the evaluation reports."""
        return ["fwd"] + [
            f"{order}/d {name}"
            for order in ("d", "d2")
            for name in ("logits", "envelope", "null", "cotangent")
            if order == "d2" or name != "cotangent"
        ]

    def evaluate(self, *, fused: bool, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        """
        Run one evaluation of the normalization and its differentiated forms.

        Parameters
        ----------
        fused : bool
            Whether to call the fused operator or the eager reference.
        dtype : torch.dtype
            Working precision of the leaves.

        Returns
        -------
        tuple of torch.Tensor
            The weights and their first and second order gradients.
        """
        logits, envelope, null_logit, seed = (
            value.to(dtype).detach().requires_grad_()
            for value in (self.logits, self.envelope, self.null_logit, self.cotangent)
        )
        if fused:
            alpha = segment_softmax(logits, envelope, null_logit, *self.csr, self.dst)
        else:
            alpha, _ = _segment_softmax_reference(
                logits, envelope, null_logit, self.dst, self.n_node
            )
        leaves = (logits, envelope, null_logit)
        first = torch.autograd.grad(alpha, leaves, seed, create_graph=True)
        probe = tuple(direction.to(dtype) for direction in self.second_cotangents)
        second = torch.autograd.grad(first, (*leaves, seed), probe)
        return tuple(x.double() for x in (alpha, *first, *second))


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.cuda_ci
@pytest.mark.usefixtures("triton_device")
@pytest.mark.usefixtures("deterministic_reductions")
@pytest.mark.parametrize(("n_node", "n_edge", "n_channel"), SOFTMAX_SHAPES)
def test_float32_matches_eager_conditioning(
    n_node: int, n_edge: int, n_channel: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hold the segmented operator to the eager reference's float32 error."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.attention import (
        segment_softmax as implementation,
    )

    def reject_fallback(*args: torch.Tensor) -> None:
        pytest.fail("NVIDIA float32 forward fell back to the eager reference")

    monkeypatch.setattr(implementation, "_segment_softmax_reference", reject_fallback)
    for seed in DRAW_SEEDS:
        case = _SegmentSoftmaxCase(n_node, n_edge, n_channel, seed=seed)
        fused = case.evaluate(fused=True, dtype=torch.float32)
        if seed == DRAW_SEEDS[0]:
            _assert_normalization(case, fused[0])
        assert_conditioned(
            deviations(
                case.quantity_names(),
                case.evaluate(fused=False, dtype=torch.float64),
                case.evaluate(fused=False, dtype=torch.float32),
                fused,
                # The kernel reduces each segment in CSR order while the
                # reference scatters across the whole edge axis, so the two
                # differ by the order of one summation over the segment.
                factor=4.0,
                working_dtype=torch.float32,
            ),
            seed=seed,
        )


def _assert_normalization(case: _SegmentSoftmaxCase, alpha: torch.Tensor) -> None:
    """Muted edges carry no weight and every segment retains positive null mass."""
    muted = case.envelope <= 0.0
    assert torch.all(alpha[muted] == 0.0), "a muted edge carries weight"

    segment_mass = torch.zeros(
        case.n_node, alpha.shape[1], device=alpha.device, dtype=torch.float64
    )
    segment_mass.index_add_(0, case.dst, alpha.double())
    # Every segment keeps a strictly positive null mass, so no segment
    # saturates: this is what lets a node with no surviving neighbour stay
    # well defined.
    assert torch.all(segment_mass < 1.0), "a segment consumed the null mass"


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.cuda_ci
@pytest.mark.usefixtures("triton_device")
@pytest.mark.parametrize("direction", [1.0, 1e-23])
def test_envelope_curvature_and_strided_gradients(direction: float) -> None:
    """A positive edge retains curvature after its squared mass underflows."""
    device = torch.device("cuda")
    dst = torch.tensor([0, 1, 1, 1], device=device)
    csr = edge_csr(dst, 3)
    logits = torch.tensor(
        [[0.0, 0.2, 0.1, 0.5], [0.0, 0.4, -0.4, 0.7]], device=device
    ).T
    env = logits.new_tensor([[3.62e-24, 1.0], [0.4, 2.0], [0.2, 3.0], [0.0, 4.0]])[:, 0]
    null = logits.new_tensor([0.0, 2.0, 0.0, 1.0])[::2]
    cotangent = logits.new_tensor([[1.0, 2.0, 0.2, -1.0], [0.0, 0.8, -0.2, 0.5]]).T

    def evaluate(dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        inputs = tuple(x.to(dtype).requires_grad_() for x in (logits, env, null))
        weight = segment_softmax(*inputs, *csr, dst)
        first = torch.autograd.grad(
            weight, inputs, cotangent.to(dtype), create_graph=True
        )
        projection = (inputs[0], torch.full_like(inputs[1], direction), inputs[2] + 1.0)
        second = torch.autograd.grad(first, inputs, projection)
        return tuple(x.double() for x in (weight, *first, *second))

    actual = evaluate(torch.float32)
    expected = evaluate(torch.float64)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    # For a single edge and equal logits, alpha = e**2 / (1 + e**2).
    assert actual[2][0].item() == pytest.approx(2 * env[0].item(), abs=0)
    # The null-logit cotangent contributes even at a tiny envelope direction.
    torch.testing.assert_close(actual[5][0], expected[5][0], atol=0, rtol=2e-6)
    assert actual[2][-1] == actual[5][-1] == 0


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.cuda_ci
@pytest.mark.usefixtures("triton_device")
def test_normal_mass_tiny_direction() -> None:
    """For equal logits the edge weight is e**2 / (1 + e**2)."""
    dst = torch.zeros(1, dtype=torch.int64, device="cuda")
    env = torch.tensor([1e-18], device="cuda", requires_grad=True)
    logits = env.new_zeros(1, 1)
    alpha = segment_softmax(logits, env, env.new_zeros(1), *edge_csr(dst, 1), dst)
    (slope,) = torch.autograd.grad(alpha, env, create_graph=True)
    direction = torch.full_like(env, 1e-30)
    (response,) = torch.autograd.grad(slope, env, direction)
    torch.testing.assert_close(response, 2 * direction, atol=0, rtol=1e-5)


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.usefixtures("portable_baseline")
def test_cpu_segment_softmax_trace() -> None:
    """CPU tracing keeps the weighted normalization on the portable path."""
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    cpu_logits = torch.randn(4, 2, dtype=torch.float32)
    cpu_env = torch.ones(4, dtype=torch.float32)
    cpu_null = torch.zeros(2, dtype=torch.float32)
    cpu_order = torch.arange(4, dtype=torch.int64)
    cpu_row_ptr = torch.tensor([0, 2, 4], dtype=torch.int64)
    cpu_dst = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    cpu_gm = make_fx(segment_softmax, tracing_mode="fake")(
        cpu_logits, cpu_env, cpu_null, cpu_order, cpu_row_ptr, cpu_dst
    )
    assert not any("sezm_triton" in str(n.target) for n in cpu_gm.graph.nodes)
    torch.testing.assert_close(
        cpu_gm(cpu_logits, cpu_env, cpu_null, cpu_order, cpu_row_ptr, cpu_dst),
        _segment_softmax_reference(cpu_logits, cpu_env, cpu_null, cpu_dst, 2)[0],
    )


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.usefixtures("portable_baseline")
@pytest.mark.cuda_ci
@pytest.mark.skipif(
    not is_nvidia(backend_device_type()), reason="Requires an NVIDIA GPU"
)
def test_mixed_dtype_segment_softmax_gradient() -> None:
    # Mixed-dtype segment_softmax falls back cleanly and remains differentiable.
    logits = torch.zeros(2, 2, device="cuda", dtype=torch.float32, requires_grad=True)
    env_f64 = torch.ones(2, device="cuda", dtype=torch.float64, requires_grad=True)
    null_l = torch.zeros(2, device="cuda", dtype=torch.float32, requires_grad=True)
    order = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    row_ptr = torch.tensor([0, 2], device="cuda", dtype=torch.int64)
    dst = torch.tensor([0, 0], device="cuda", dtype=torch.int64)
    got = segment_softmax(logits, env_f64, null_l, order, row_ptr, dst)
    ref = _segment_softmax_reference(logits, env_f64, null_l, dst, 1)[0]
    torch.testing.assert_close(got, ref)
    got.sum().backward()
    assert logits.grad is not None and env_f64.grad is not None
