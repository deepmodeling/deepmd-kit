# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare segmented attention weights and their first and second derivatives."""

from __future__ import (
    annotations,
)

import pytest
import torch

from deepmd.execution.kernels.dpa4.gpu.nv.triton.segment_softmax import (
    _segment_softmax_reference,
    segment_softmax,
)
from deepmd.execution.kernels.dpa4.topology import (
    edge_csr,
)

from .conditioning import (
    DRAW_SEEDS,
    assert_conditioned,
    deviations,
)

pytestmark = [pytest.mark.cuda_ci, pytest.mark.usefixtures("triton_device")]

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


@pytest.mark.usefixtures("deterministic_reductions")
@pytest.mark.parametrize(("n_node", "n_edge", "n_channel"), SOFTMAX_SHAPES)
def test_float32_matches_eager_conditioning(
    n_node: int, n_edge: int, n_channel: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hold the segmented operator to the eager reference's float32 error."""
    from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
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
