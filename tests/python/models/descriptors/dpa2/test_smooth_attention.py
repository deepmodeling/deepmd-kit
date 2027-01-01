# SPDX-License-Identifier: LGPL-3.0-or-later
"""Slot occupancy and derivatives of full-neighborhood Repformer attention."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa2.smooth_attention import (
    SmoothAttention,
    slot_occupancy,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    compute_smooth_weight,
)
from deepmd.tensors.segments import (
    segment_softmax,
)


def _smooth_weights(
    data: np.ndarray | torch.Tensor,
    segment_ids: np.ndarray | torch.Tensor,
    num_segments: int,
    *,
    slot_weight: np.ndarray | torch.Tensor,
    capacity: int,
    phantom_logit: float = 0.0,
    mask: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | torch.Tensor:
    """Normalize already switched logits using their per-key slot fractions."""
    attention = SmoothAttention.full(slot_weight, segment_ids, num_segments, capacity)
    return attention.weights(data, segment_ids, num_segments, phantom_logit, mask)


class TestSmoothAttention:
    """A row exceeding its slot budget can have logits below the vacant logit.

    Occupancy keeps the denominator positive when the signed sum of
    exponentials would vanish. At the cutoff an entering edge must approach
    both the vacant logit and zero occupancy.
    """

    @pytest.mark.parametrize(
        "dtype,radius", [(torch.float32, 3.998), (torch.float16, 3.99)]
    )
    @pytest.mark.parametrize("pair", [False, True])
    def test_near_cutoff_gradients(
        self, dtype: torch.dtype, radius: float, pair: bool
    ) -> None:
        """A weak key competes with a strongly negative logit in a full row."""
        ids = torch.zeros(2, dtype=torch.int64, device="cpu")
        distance = torch.tensor([1.0, radius], dtype=dtype, device="cpu")

        def response(precision: torch.dtype) -> tuple[torch.Tensor, ...]:
            r = distance.to(precision).requires_grad_()
            logits = r.new_tensor([[-40.0], [0.0]], requires_grad=True)
            sw = compute_smooth_weight(r, 2.0, 4.0)
            attention = SmoothAttention.full(sw, ids, 1, 1)
            if pair:
                attention = attention.for_pairs(ids, ids, torch.arange(2, device="cpu"))
            weights = attention.normalize(logits, ids, ids == 0, 2 if pair else 1, 20.0)
            grad = torch.autograd.grad(weights.sum(), r, create_graph=True)[0]
            mixed = torch.autograd.grad(grad.sum(), logits)[0]
            return weights.double(), grad.double(), mixed.double()

        torch.testing.assert_close(
            response(dtype),
            response(torch.float64),
            atol=0,
            rtol=1e-5 if dtype == torch.float32 else 0.07,
        )

    def test_vacancies_follow_active_keys(self) -> None:
        """Masked entries cannot fill a slot or shift the exponential."""
        data = np.array([0.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0])
        weights = _smooth_weights(
            data,
            np.array([0, 0, 1, 1, 2, 2, 2]),
            3,
            mask=np.isfinite(data),
            capacity=2,
            slot_weight=np.isfinite(data).astype(data.dtype),
        )
        np.testing.assert_allclose(weights, [0.5, 0, 0.5, 0.5, 0.5, 0.5, 0.5])

    def test_cutoff_crossing_continuous_below_phantom(self) -> None:
        """The fixed edge's weight approaches one as the second edge exits.

        The crossing edge's logit is (raw + shift) * s - shift = -20 - 10 s,
        where s is the envelope. The fixed edge has logit -30.
        """
        outside = _smooth_weights(
            np.array([-30.0]),
            np.array([0]),
            1,
            capacity=1,
            phantom_logit=-20.0,
            slot_weight=np.ones(1),
        )
        np.testing.assert_array_equal(outside, [1.0])
        prev_gap = None
        # gap decays linearly in s (slope ~ exp(10), the fixed edge's own
        # denominator share), so drive s deep enough to see convergence
        for s in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
            w = _smooth_weights(
                np.array([-30.0, -20.0 - 10.0 * s]),
                np.array([0, 0]),
                1,
                capacity=1,
                phantom_logit=-20.0,
                slot_weight=np.array([1.0, s]),
            )
            assert np.all(np.isfinite(w))
            gap = abs(float(w[0]) - 1.0)
            if prev_gap is not None:
                assert gap < prev_gap  # converging, not plateauing at a jump
            prev_gap = gap
        assert prev_gap < 1e-7  # the fixed edge recovers its outside weight

    def test_smooth_across_signed_denominator_zero(self) -> None:
        """Successive weight differences shrink under grid refinement."""

        def max_step(num: int) -> float:
            # exp(-21) + exp(l) - exp(-20) vanishes at the crossing.
            crossing = np.log(np.exp(-20.0) - np.exp(-21.0))
            logits = np.full((num, 2), -21.0)
            logits[:, 1] = np.linspace(crossing - 0.5, crossing + 0.5, num)
            weights = _smooth_weights(
                logits.ravel(),
                np.repeat(np.arange(num), 2),
                num,
                capacity=1,
                phantom_logit=-20.0,
                slot_weight=np.ones(2 * num),
            )
            assert np.all(np.isfinite(weights))
            assert np.all((weights >= 0.0) & (weights <= 3.2))
            return float(np.abs(np.diff(weights.reshape(num, 2), axis=0)).max())

        step_coarse = max_step(201)
        step_fine = max_step(2001)
        assert step_fine < 0.2 * step_coarse, (
            f"steps do not shrink under refinement (coarse {step_coarse:.4f} "
            f"-> fine {step_fine:.4f}): discontinuity or pole at the crossing"
        )

    def test_filled_rows_match_dense(self) -> None:
        """A filled row has the ordinary dense softmax at every logit."""
        data = np.array([-30.0, -30.0])
        seg = np.array([0, 0], dtype=np.int64)
        w = _smooth_weights(
            data,
            seg,
            1,
            capacity=2,
            phantom_logit=-20.0,
            slot_weight=np.ones(2),
        )
        np.testing.assert_array_equal(w, [0.5, 0.5])
        # Filling the row exactly must recover the ordinary softmax bit for bit.
        rng = np.random.default_rng(11)
        data = rng.normal(size=9) * 30.0
        seg = np.repeat(np.arange(3), 3)
        w_zero = _smooth_weights(
            data,
            seg,
            3,
            capacity=3,
            phantom_logit=-20.0,
            slot_weight=np.ones(9),
        )
        w_none = segment_softmax(data, seg, 3)
        np.testing.assert_array_equal(w_zero, w_none)

    @pytest.mark.parametrize(
        ("data", "count", "rtol", "atol"),
        [
            (np.array([-30.0, -30.0]), 1, 1e-15, 0.0),
            (np.random.default_rng(3).normal(size=7), 3, 1e-12, 1e-15),
        ],
    )
    def test_unfilled_slots(
        self, data: np.ndarray, count: int, rtol: float, atol: float
    ) -> None:
        """Unfilled slots contribute the vacant logit to the denominator."""
        weights = _smooth_weights(
            data,
            np.zeros(len(data), dtype=np.int64),
            1,
            capacity=len(data) + count,
            phantom_logit=-20.0,
            slot_weight=np.ones_like(data),
        )
        full = np.concatenate([data, np.full(count, -20.0)])
        ref = np.exp(full - full.max())
        np.testing.assert_allclose(
            weights, ref[: len(data)] / ref.sum(), rtol=rtol, atol=atol
        )

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    def test_overfull_row_backward(self, dtype: torch.dtype) -> None:
        """Both real logits are below the vacant logit with a binding budget."""
        data = torch.tensor([-65.0, -65.0, -20.0], dtype=dtype, requires_grad=True)
        weights = _smooth_weights(
            data,
            torch.zeros(3, dtype=torch.int64),
            1,
            capacity=1,
            phantom_logit=-20.0,
            slot_weight=data.new_tensor([1.0, 1.0, 0.0]),
        )
        (weights * data.new_tensor([1.0, 2.0, 3.0])).sum().backward()
        # The two real keys each occupy half a slot. The zero-switch key
        # at the vacancy logit cannot set the numerical shift.
        torch.testing.assert_close(weights, data.new_tensor([1.0, 1.0, 0.0]))
        torch.testing.assert_close(data.grad, data.new_tensor([-0.5, 0.5, 0.0]))

    @pytest.mark.parametrize(
        ("dtype", "raw", "tail"),
        [(torch.float16, -65.0, 3.99), (torch.float32, -45.0, 3.999)],
    )
    def test_overfull_row_near_cutoff(
        self, dtype: torch.dtype, raw: float, tail: float
    ) -> None:
        """A small positive key retains a finite weight and distance derivative."""
        ids = torch.zeros(3, dtype=torch.int64)

        def response(r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            r.requires_grad_()
            switch = compute_smooth_weight(r, 3.0, 4.0)
            attention = SmoothAttention.full(switch, ids, 1, 1)
            logits = r.new_full((3, 1), raw)
            weight = attention.normalize(logits, ids, ids == 0, 1, 20.0)[-1, 0]
            (gradient,) = torch.autograd.grad(weight, r)
            return weight, gradient[-1]

        radius = torch.tensor([2.0, 2.0, tail], dtype=dtype)
        actual = response(radius)
        expected = response(radius.detach().double())
        assert actual[0].dtype == dtype
        torch.testing.assert_close(actual[0].double(), expected[0], rtol=5e-4, atol=0)
        torch.testing.assert_close(
            actual[1].double(), expected[1], rtol=5e-5, atol=5e-5
        )


def _bisect_theta(sw: np.ndarray, cap: float) -> np.ndarray:
    def h(t: np.ndarray) -> np.ndarray:
        return np.where(t >= 1.0, 1.0, t * (2.0 - t))

    if np.count_nonzero(sw) <= cap:
        return (sw > 0).astype(np.float64)
    lo, hi = 0.0, 2.0 * cap / max(sw.sum(), 1e-300)
    while h(sw * hi).sum() < cap:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if h(sw * mid).sum() < cap:
            lo = mid
        else:
            hi = mid
    return h(sw * hi)


class TestSlotOccupancy:
    """Capped water-filling occupancy (the phantom-denominator slot model)."""

    def test_binding_matches_bisection(self) -> None:
        rng = np.random.default_rng(7)
        seg = np.repeat([0, 1], [4, 5])
        sw = rng.uniform(size=len(seg))
        for cap in (1, 2, 3, 4, 5):
            expected = np.concatenate(
                [_bisect_theta(sw[seg == i], cap) for i in range(2)]
            )
            array, vacant = slot_occupancy(sw, seg, 2, cap)
            tensor, slots = slot_occupancy(
                torch.from_numpy(sw), torch.from_numpy(seg), 2, cap
            )
            np.testing.assert_allclose(array, expected, atol=1e-10)
            np.testing.assert_allclose(tensor.numpy(), expected, atol=1e-10)
            np.testing.assert_array_equal(vacant, np.maximum(cap - np.array([4, 5]), 0))
            np.testing.assert_array_equal(slots.numpy(), vacant)

    def test_ties_and_zeros(self) -> None:
        sw = np.array([1.0, 1.0, 1.0, 0.0])
        seg = np.zeros(4, dtype=np.int64)
        theta, _ = slot_occupancy(sw, seg, 1, 1)
        np.testing.assert_allclose(theta, [1 / 3, 1 / 3, 1 / 3, 0.0], rtol=1e-12)

        # The cutoff tail lies below the rounding error of a full slot.
        # Both equal leading weights must remain on the same branch.
        sw = np.array([1.0, 1.0, 1e-18, 0.0])
        theta, _ = slot_occupancy(sw, seg, 1, 2)
        np.testing.assert_allclose(theta, [1.0, 1.0, 2e-18, 0.0], rtol=1e-8)

    def test_empty_segment_no_nan(self) -> None:
        theta, vacant = slot_occupancy(np.array([0.5]), np.array([1]), 3, 2)
        np.testing.assert_array_equal(vacant, [2, 1, 2])
        np.testing.assert_array_equal(theta, [1.0])


class TestGradientContinuity:
    """Continuous force contributions require continuous weight gradients."""

    @staticmethod
    def _w(l0: float) -> np.ndarray:
        return _smooth_weights(
            np.array([l0, -18.0]),
            np.array([0, 0]),
            1,
            capacity=1,
            phantom_logit=-20.0,
            slot_weight=np.ones(2),
        )

    def test_left_right_slope_match_at_phantom_logit(self) -> None:
        """Both weights have equal one-sided slopes at the vacant logit."""
        d = 1e-6
        left = (self._w(-20.0 - d) - self._w(-20.0 - 3.0 * d)) / (2.0 * d)
        right = (self._w(-20.0 + 3.0 * d) - self._w(-20.0 + d)) / (2.0 * d)
        assert np.all(np.abs(left) > 1e-4)  # nontrivial slopes
        np.testing.assert_allclose(left, right, rtol=5e-3)

    def test_theta_derivative_smooth_across_active_set_change(self) -> None:
        """The occupancy derivative vanishes continuously at saturation.

        A kink would leave a finite jump under grid refinement.
        """

        def max_step(num: int) -> float:
            # The plateau transition for weights [1, 0.2, s] lies near s = 0.4.
            step = 1e-7
            weights = np.tile([1.0, 0.2, 0.0], (num, 1))
            weights[:, 2] = np.linspace(0.2, 0.6, num)
            segment = np.repeat(np.arange(num), 3)
            weights[:, 2] += step
            hi, _ = slot_occupancy(weights.ravel(), segment, num, 2)
            weights[:, 2] -= 2 * step
            lo, _ = slot_occupancy(weights.ravel(), segment, num, 2)
            slope = (hi - lo).reshape(num, 3) / (2 * step)
            return float(np.abs(np.diff(slope, axis=0)).max())

        coarse = max_step(41)
        fine = max_step(401)
        assert fine < 0.3 * coarse, (
            f"theta derivative steps do not shrink under refinement "
            f"({coarse:.5f} -> {fine:.5f}): active-set transition is not C1"
        )


class TestFloat32HighLogitBackward:
    """A high segment maximum can make the phantom exponential subnormal.

    Computing its reciprocal can overflow in the inactive branch of the
    backward pass and contaminate the gradient through multiplication by zero.
    The log-space calculation must reproduce the dense softmax derivative.
    """

    @pytest.mark.parametrize(
        ("logits", "capacity"),
        [((20.0, 21.0), 1), ((24.0, 25.0), 2), ((68.0, 69.0), 2)],
    )
    def test_torch_high_logits_backward_finite(
        self, logits: tuple[float, float], capacity: int
    ) -> None:
        data = torch.tensor(
            logits, dtype=torch.float32, requires_grad=True, device="cpu"
        )
        ids = torch.tensor([0, 0], dtype=torch.int64, device="cpu")
        w = _smooth_weights(
            data,
            ids,
            1,
            capacity=capacity,
            phantom_logit=-20.0,
            slot_weight=torch.ones(2, dtype=torch.float32, device="cpu"),
        )
        v = torch.tensor([1.0, 2.0], device="cpu")
        (w * v).sum().backward()
        assert torch.all(torch.isfinite(data.grad))
        w64 = np.exp(np.asarray(logits, dtype=np.float64) - max(logits))
        w64 = w64 / w64.sum()
        ref = w64 * (np.array([1.0, 2.0]) - (w64 * [1.0, 2.0]).sum())
        assert np.abs(ref).max() > 0.1
        np.testing.assert_allclose(data.grad.numpy(), ref, rtol=1e-4)


class TestFloat32WaterFillingStability:
    """Tiny suffixes must retain their contribution to the capacity equation."""

    def test_small_suffix_moments(self) -> None:
        sw = torch.tensor(
            [1.0, 0.1, 0.01, 5e-10], dtype=torch.float32, requires_grad=True
        )
        theta, _ = slot_occupancy(sw, torch.zeros(4, dtype=torch.int64), 1, 3)
        # The last key takes occupancy from its neighbor, conserving the budget.
        (total,) = torch.autograd.grad(theta.sum(), sw, retain_graph=True)
        (third,) = torch.autograd.grad(theta[2], sw)
        data = sw.detach().double().numpy()
        step = np.array([0, 0, 0, 1e-11])
        diff = _bisect_theta(data + step, 3) - _bisect_theta(data - step, 3)
        np.testing.assert_allclose(theta.detach(), _bisect_theta(data, 3), rtol=1e-6)
        assert total[-1].item() == pytest.approx(0, abs=1e-6)
        assert third[-1].item() == pytest.approx(diff[2] / (2 * step[-1]), rel=1e-5)

    def test_log_spaced_float32_weights_match_bisection(self) -> None:
        rng = np.random.default_rng(17)
        for cap in (1, 2, 5):
            sw = (10.0 ** rng.uniform(-8, 0, size=12)).astype(np.float32)
            seg = np.zeros(12, dtype=np.int64)
            theta, _ = slot_occupancy(sw, seg, 1, cap)
            ref = _bisect_theta(sw.astype(np.float64), cap)
            np.testing.assert_allclose(theta.astype(np.float64), ref, atol=1e-4)
            np.testing.assert_allclose(float(theta.sum()), cap, rtol=1e-4)

    def test_float32_forward_matches_float64_reference(self) -> None:
        """Use identical quantized inputs for the two precisions."""
        data32 = np.full(4, -30.0, dtype=np.float32)
        sw32 = np.array([1.0, 0.1, 0.01, 5e-7], dtype=np.float32)
        seg = np.zeros(4, dtype=np.int64)
        w32 = _smooth_weights(
            data32,
            seg,
            1,
            capacity=3,
            phantom_logit=-20.0,
            slot_weight=sw32,
        )
        w64 = _smooth_weights(
            data32.astype(np.float64),
            seg,
            1,
            capacity=3,
            phantom_logit=-20.0,
            slot_weight=sw32.astype(np.float64),
        )
        np.testing.assert_allclose(w32.astype(np.float64), w64, rtol=1e-3, atol=1e-6)
