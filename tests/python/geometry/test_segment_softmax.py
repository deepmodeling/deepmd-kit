# SPDX-License-Identifier: LGPL-3.0-or-later
"""Softmax stability, occupancy and derivatives of full neighborhoods."""

from types import (
    ModuleType,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    segment_softmax,
)
from deepmd.dpmodel.neighbor.graph.attention import (
    attention_tiles,
)


class TestSegmentSoftmax:
    def test_matches_dense(self) -> None:
        logits = np.array([1.0, 2.0, 0.5, -1.0])
        ids = np.array([0, 0, 0, 1], dtype=np.int64)
        w = segment_softmax(logits, ids, 2)
        ref0 = np.exp(np.array([1.0, 2.0, 0.5]) - 2.0)
        ref0 = ref0 / ref0.sum()
        np.testing.assert_allclose(w[:3], ref0, atol=1e-12)
        np.testing.assert_allclose(w[3], 1.0, atol=1e-12)

    def test_attention_tiles_with_vacancies(self) -> None:
        """Short and long rows share blocks without sharing softmax denominators."""
        rng = np.random.default_rng(42)
        dst = rng.permutation(np.repeat(np.arange(3), [3, 64, 5]))
        active = np.arange(dst.size) % 11 != 0
        query, key, value = rng.normal(size=(3, dst.size, 4))
        tiles = attention_tiles(dst, active, 3, presorted=False)
        vacancies = np.arange(dst.size) % 3
        weights = tiles.softmax(tiles.dot(query, key), vacant_count=vacancies)
        result = tiles.combine(weights, value)
        expected = np.zeros_like(value)
        for center in range(3):
            take = active & (dst == center)
            ex = np.exp(query[take] @ key[take].T)
            denom = ex.sum(axis=1) + vacancies[take]
            expected[take] = (ex @ value[take]) / denom[:, None]
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

    def test_stable_large_logits(self) -> None:
        logits = np.array([1e30, 1e30 + 1.0])
        ids = np.array([0, 0], dtype=np.int64)
        w = segment_softmax(logits, ids, 1)
        assert not np.any(np.isnan(w))
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-12)

    @pytest.mark.parametrize("xp", [np, torch])
    def test_masked_channels_and_empty_segments(self, xp: ModuleType) -> None:
        """Large masked entries cannot change another entry's denominator."""
        logits = np.array([[1.0, 2.0], [4.0, 0.5], [1e5, 1e5], [3.0, -0.4], [1.0, 0.1]])
        ids = np.array([0, 1, 0, 0, 2])
        mask = np.array([True, True, False, True, False])
        actual = segment_softmax(
            xp.asarray(logits), xp.asarray(ids), 4, mask=xp.asarray(mask)
        )
        expected = np.zeros_like(logits)
        weights = np.exp(logits[[0, 3]] - logits[[0, 3]].max(axis=0))
        expected[[0, 3]] = weights / weights.sum(axis=0)
        expected[1] = 1.0
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-15)


class TestSignedPhantomStrictPositivity:
    """A row exceeding its slot budget can have logits below the vacant logit.

    Occupancy keeps the denominator positive when the signed sum of
    exponentials would vanish. At the cutoff an entering edge must approach
    both the vacant logit and zero occupancy.
    """

    def test_two_entries_below_the_vacant_logit(self) -> None:
        data = np.array([-21.0, -21.0])
        seg = np.array([0, 0])
        w = segment_softmax(
            data,
            seg,
            1,
            phantom_count=np.array([-1.0]),  # sel - n_real = 1 - 2
            phantom_logit=-20.0,
            slot_weight=np.ones(2),
        )
        assert np.all(np.isfinite(w))
        assert np.all(w >= 0.0)
        # With occupancy 1/2, the upper bound is 2 e / (e - 1).
        assert np.all(w <= 3.2)

    def test_three_entries_far_below_the_vacant_logit(self) -> None:
        data = np.array([-100.0, -100.0, -100.0])
        seg = np.array([0, 0, 0])
        w = segment_softmax(
            data,
            seg,
            1,
            phantom_count=np.array([-2.0]),  # sel=1, n_real=3
            phantom_logit=-20.0,
            slot_weight=np.ones(3),
        )
        assert np.all(np.isfinite(w))
        assert np.all(w >= 0.0)
        # theta = 1/3 each: every deep-suppressed entry sees the denominator
        # it would see alone (dense n=1=sel gives w=1); bounded by n/sel.
        np.testing.assert_allclose(w, [1.0, 1.0, 1.0], rtol=1e-12)

    def test_missing_slot_weight_raises(self) -> None:
        with pytest.raises(ValueError, match="slot_weight"):
            segment_softmax(
                np.array([-21.0, -21.0]),
                np.array([0, 0]),
                1,
                phantom_count=np.array([-1.0]),
                phantom_logit=-20.0,
            )

    def test_cutoff_crossing_continuous_below_phantom(self) -> None:
        """The fixed edge's weight approaches one as the second edge exits.

        The crossing edge's logit is (raw + shift) * s - shift = -20 - 10 s,
        where s is the envelope. The fixed edge has logit -30.
        """
        outside = segment_softmax(
            np.array([-30.0]),
            np.array([0]),
            1,
            phantom_count=np.array([0.0]),
            phantom_logit=-20.0,
            slot_weight=np.ones(1),
        )
        np.testing.assert_array_equal(outside, [1.0])
        prev_gap = None
        # gap decays linearly in s (slope ~ exp(10), the fixed edge's own
        # denominator share), so drive s deep enough to see convergence
        for s in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
            w = segment_softmax(
                np.array([-30.0, -20.0 - 10.0 * s]),
                np.array([0, 0]),
                1,
                phantom_count=np.array([-1.0]),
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
            weights = segment_softmax(
                logits.ravel(),
                np.repeat(np.arange(num), 2),
                num,
                phantom_count=-np.ones(num),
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

    def test_zero_phantom_count_below_phantom_exact_dense(self) -> None:
        """A filled row has the ordinary dense softmax at every logit."""
        data = np.array([-30.0, -30.0])
        seg = np.array([0, 0], dtype=np.int64)
        w = segment_softmax(
            data,
            seg,
            1,
            phantom_count=np.array([0.0]),
            phantom_logit=-20.0,
            slot_weight=np.ones(2),
        )
        np.testing.assert_array_equal(w, [0.5, 0.5])
        # and BIT-equal to the phantom-free primitive on generic data
        rng = np.random.default_rng(11)
        data = rng.normal(size=9) * 30.0  # spans far below AND above -20
        seg = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2], dtype=np.int64)
        w_zero = segment_softmax(
            data,
            seg,
            3,
            phantom_count=np.zeros(3),
            phantom_logit=-20.0,
            slot_weight=np.ones(9),
        )
        w_none = segment_softmax(data, seg, 3)
        np.testing.assert_array_equal(w_zero, w_none)

    def test_positive_count_below_phantom_exact_dense(self) -> None:
        """Unfilled slots contribute the vacant logit to the denominator."""
        data = np.array([-30.0, -30.0])
        seg = np.array([0, 0], dtype=np.int64)
        w = segment_softmax(
            data,
            seg,
            1,
            phantom_count=np.array([1.0]),
            phantom_logit=-20.0,
            slot_weight=np.ones(2),
        )
        full = np.array([-30.0, -30.0, -20.0])
        ref = np.exp(full - full.max())
        ref = ref / ref.sum()
        np.testing.assert_allclose(w, ref[:2], rtol=1e-15, atol=0.0)

    def test_negative_count_backward(self) -> None:
        """Both real logits are below the vacant logit with a binding budget."""
        data = torch.tensor([-21.0, -21.0], dtype=torch.float32, requires_grad=True)
        weights = segment_softmax(
            data,
            torch.zeros(2, dtype=torch.int64),
            1,
            phantom_count=torch.tensor([-1.0], dtype=data.dtype),
            phantom_logit=-20.0,
            slot_weight=torch.ones_like(data),
        )
        (weights * data.new_tensor([1.0, 2.0])).sum().backward()
        assert torch.all(torch.isfinite(data.grad))
        assert torch.any(data.grad != 0)

    def test_three_unfilled_slots(self) -> None:
        rng = np.random.default_rng(3)
        data = rng.normal(size=7)  # normal-scale logits, shift 20 below
        seg = np.zeros(7, dtype=np.int64)
        weights = segment_softmax(
            data,
            seg,
            1,
            phantom_count=np.array([3.0]),
            phantom_logit=-20.0,
            slot_weight=np.ones(7),
        )
        # reference: the exact fixed-width softmax with 3 phantom slots
        full = np.concatenate([data, np.full(3, -20.0)])
        ref = np.exp(full - full.max())
        ref = ref / ref.sum()
        np.testing.assert_allclose(weights, ref[:7], rtol=1e-12, atol=1e-15)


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

    def test_unbinding_capacity_is_bitwise_one(self) -> None:
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        rng = np.random.default_rng(5)
        sw = rng.uniform(0.01, 1.0, size=6)
        seg = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        theta = _slot_occupancy(sw, seg, 2, np.array([3.0, 5.0]))
        np.testing.assert_array_equal(theta, np.ones(6))  # bitwise

    def test_binding_matches_bisection(self) -> None:
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        rng = np.random.default_rng(7)
        for cap0, cap1 in [(1.0, 2.0), (2.0, 3.0), (1.0, 1.0)]:
            sw = rng.uniform(0.0, 1.0, size=9)
            seg = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
            theta = _slot_occupancy(sw, seg, 2, np.array([cap0, cap1]))
            ref = np.concatenate(
                [_bisect_theta(sw[:4], cap0), _bisect_theta(sw[4:], cap1)]
            )
            np.testing.assert_allclose(theta, ref, atol=1e-10)
            # capacity respected
            assert theta[:4].sum() <= cap0 + 1e-10
            assert theta[4:].sum() <= cap1 + 1e-10

    def test_ties_and_zeros(self) -> None:
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        sw = np.array([1.0, 1.0, 1.0, 0.0])
        seg = np.zeros(4, dtype=np.int64)
        theta = _slot_occupancy(sw, seg, 1, np.array([1.0]))
        np.testing.assert_allclose(theta, [1 / 3, 1 / 3, 1 / 3, 0.0], rtol=1e-12)

    def test_empty_segment_no_nan(self) -> None:
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        theta = _slot_occupancy(
            np.array([0.5]), np.array([1], dtype=np.int64), 3, np.full(3, 2.0)
        )
        assert np.all(np.isfinite(theta))
        np.testing.assert_array_equal(theta, [1.0])

    def test_torch_matches_numpy(self) -> None:
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        rng = np.random.default_rng(11)
        sw = rng.uniform(0.0, 1.0, size=8)
        seg = np.array([0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
        cap = np.array([2.0, 1.0])
        ref = _slot_occupancy(sw, seg, 2, cap)
        out = _slot_occupancy(
            torch.from_numpy(sw), torch.from_numpy(seg), 2, torch.from_numpy(cap)
        )
        np.testing.assert_allclose(out.numpy(), ref, atol=1e-14)


class TestGradientContinuity:
    """Continuous force contributions require continuous weight gradients."""

    @staticmethod
    def _w(l0: float) -> np.ndarray:
        return segment_softmax(
            np.array([l0, -18.0]),
            np.array([0, 0]),
            1,
            phantom_count=np.array([-1.0]),  # sel=1, n=2: binding, theta=1/2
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
        """The occupancy's water-filling active-set transition (an entry
        crossing the saturation plateau) is C1: the plateau's zero slope
        makes the FD derivative of theta continuous.  A pole or kink would
        keep an O(1) derivative step under grid refinement.
        """
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        def max_step(num: int) -> float:
            # The plateau transition for weights [1, 0.2, s] lies near s = 0.4.
            step = 1e-7
            weights = np.tile([1.0, 0.2, 0.0], (num, 1))
            weights[:, 2] = np.linspace(0.2, 0.6, num)
            segment = np.repeat(np.arange(num), 3)
            capacity = np.full(num, 2.0)
            weights[:, 2] += step
            hi = _slot_occupancy(weights.ravel(), segment, num, capacity)
            weights[:, 2] -= 2 * step
            lo = _slot_occupancy(weights.ravel(), segment, num, capacity)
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
        ("logits", "count"),
        [((20.0, 21.0), -1.0), ((24.0, 25.0), 0.0), ((68.0, 69.0), 0.0)],
    )
    def test_torch_high_logits_backward_finite(
        self, logits: tuple[float, float], count: float
    ) -> None:
        data = torch.tensor(
            logits, dtype=torch.float32, requires_grad=True, device="cpu"
        )
        ids = torch.tensor([0, 0], dtype=torch.int64, device="cpu")
        w = segment_softmax(
            data,
            ids,
            1,
            phantom_count=torch.tensor([count], dtype=torch.float32, device="cpu"),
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
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        sw = np.array([1.0, 0.1, 0.01, 5e-7], dtype=np.float32)
        seg = np.zeros(4, dtype=np.int64)
        theta = _slot_occupancy(sw, seg, 1, np.array([3.0], dtype=np.float32))
        ref = _bisect_theta(sw.astype(np.float64), 3.0)
        # The last two slots have occupancies of about 0.999901 and 0.000099.
        np.testing.assert_allclose(theta.astype(np.float64), ref, atol=1e-5)
        np.testing.assert_allclose(float(theta.sum()), 3.0, rtol=1e-5)

    def test_log_spaced_float32_weights_match_bisection(self) -> None:
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        rng = np.random.default_rng(17)
        for cap in (1.0, 2.0, 5.0):
            sw = (10.0 ** rng.uniform(-8, 0, size=12)).astype(np.float32)
            seg = np.zeros(12, dtype=np.int64)
            theta = _slot_occupancy(sw, seg, 1, np.array([cap], dtype=np.float32))
            ref = _bisect_theta(sw.astype(np.float64), cap)
            np.testing.assert_allclose(theta.astype(np.float64), ref, atol=1e-4)
            np.testing.assert_allclose(float(theta.sum()), cap, rtol=1e-4)

    def test_float32_forward_matches_float64_reference(self) -> None:
        """Use identical quantized inputs for the two precisions."""
        data32 = np.full(4, -30.0, dtype=np.float32)
        sw32 = np.array([1.0, 0.1, 0.01, 5e-7], dtype=np.float32)
        seg = np.zeros(4, dtype=np.int64)
        w32 = segment_softmax(
            data32,
            seg,
            1,
            phantom_count=np.array([-1.0], dtype=np.float32),  # sel=3, n=4
            phantom_logit=-20.0,
            slot_weight=sw32,
        )
        w64 = segment_softmax(
            data32.astype(np.float64),
            seg,
            1,
            phantom_count=np.array([-1.0]),
            phantom_logit=-20.0,
            slot_weight=sw32.astype(np.float64),
        )
        np.testing.assert_allclose(w32.astype(np.float64), w64, rtol=1e-3, atol=1e-6)
