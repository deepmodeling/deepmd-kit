# SPDX-License-Identifier: LGPL-3.0-or-later
"""segment_max / segment_softmax (NeighborGraph PR-D segment toolkit)."""

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.graph import (
    segment_max,
    segment_softmax,
    segment_sum,
)
from deepmd.dpmodel.neighbor.graph.attention import (
    attention_tiles,
)


class TestSegmentMax:
    def test_basic(self) -> None:
        data = np.array([1.0, 5.0, 2.0, -3.0])
        ids = np.array([0, 0, 2, 2], dtype=np.int64)
        out = segment_max(data, ids, 3)
        assert out[0] == 5.0
        assert np.isneginf(out[1])  # empty segment
        assert out[2] == 2.0

    def test_trailing_dims(self) -> None:
        data = np.array([[1.0, -2.0], [3.0, -4.0], [0.0, 9.0]])
        ids = np.array([1, 1, 0], dtype=np.int64)
        out = segment_max(data, ids, 2)
        np.testing.assert_allclose(out[0], [0.0, 9.0])
        np.testing.assert_allclose(out[1], [3.0, -2.0])

    def test_torch_matches_numpy(self) -> None:
        import torch

        data = np.array([0.3, 1.2, -0.7, 2.0])
        ids = np.array([0, 0, 1, 1], dtype=np.int64)
        ref = segment_max(data, ids, 2)
        out = segment_max(torch.from_numpy(data), torch.from_numpy(ids), 2)
        np.testing.assert_allclose(out.numpy(), ref)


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

    def test_masked_entries_zero(self) -> None:
        logits = np.array([1.0, 2.0, 3.0])
        ids = np.array([0, 0, 0], dtype=np.int64)
        mask = np.array([True, False, True])
        w = segment_softmax(logits, ids, 1, mask=mask)
        assert w[1] == 0.0
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-12)
        # masked entry excluded from the denominator too
        ref = np.exp(np.array([1.0, 3.0]) - 3.0)
        ref = ref / ref.sum()
        np.testing.assert_allclose(w[[0, 2]], ref, atol=1e-12)

    def test_all_masked_segment_is_zero_no_nan(self) -> None:
        logits = np.array([1.0, 2.0, 5.0])
        ids = np.array([0, 0, 1], dtype=np.int64)
        mask = np.array([True, True, False])
        w = segment_softmax(logits, ids, 2, mask=mask)
        assert not np.any(np.isnan(w))
        assert w[2] == 0.0

    def test_empty_segment_no_nan(self) -> None:
        logits = np.array([1.0, 2.0])
        ids = np.array([0, 0], dtype=np.int64)
        w = segment_softmax(logits, ids, 3)
        assert not np.any(np.isnan(w))

    def test_torch_matches_numpy(self) -> None:
        import torch

        logits = np.array([0.3, 1.2, -0.7, 2.0])
        ids = np.array([0, 0, 1, 1], dtype=np.int64)
        mask = np.array([True, True, True, False])
        ref = segment_softmax(logits, ids, 2, mask=mask)
        out = segment_softmax(
            torch.from_numpy(logits),
            torch.from_numpy(ids),
            2,
            mask=torch.from_numpy(mask),
        )
        np.testing.assert_allclose(out.numpy(), ref, atol=1e-12)


def test_masked_entry_larger_than_unmasked_max_no_nan() -> None:
    """A masked entry FAR ABOVE the unmasked max must not poison the segment.

    Regression (CodeRabbit #5715): shifting the raw data let a huge masked
    logit overflow exp() to inf, and inf * 0 (mask multiply) = nan summed into
    the denominator, contaminating every entry of the segment. The shift must
    use the masked (-inf) values so masked entries exp() to exactly zero.
    """
    data = np.array([1.0, 2.0, 1e5], dtype=np.float64)  # 1e5 - 2 >> 709
    ids = np.zeros(3, dtype=np.int64)
    mask = np.array([True, True, False])
    out = segment_softmax(data, ids, 1, mask=mask)
    assert np.all(np.isfinite(out))
    ref = np.exp([1.0, 2.0]) / np.exp([1.0, 2.0]).sum()
    np.testing.assert_allclose(out[:2], ref, rtol=1e-12)
    assert out[2] == 0.0


class TestSignedPhantomStrictPositivity:
    """The phantom denominator must stay strictly positive AND
    cutoff-continuous for arbitrary finite logits (OutisLi / njzjz-bot
    review, rounds 2-5).

    Real logits are not bounded below by ``phantom_logit``: the smooth
    envelope maps pre-shift logits ``raw < -attnw_shift`` to
    ``l < phantom_logit`` whenever ``sw > 0``.  With a negative count the
    raw signed denominator ``sum exp(l) + (sel - n) exp(ph)`` then crosses
    zero (e.g. ``sel=1``, logits ``[-21, -21]``, ``ph=-20``) -- a pole.  A
    count-gated denominator floor fixed the pole but switched on
    DISCONTINUOUSLY when a boundary edge flipped the count from 0 to -1
    (round 5).  The soft slot-occupancy denominator (capped water-filling
    of the ``slot_weight`` envelope, see ``segment_softmax`` Notes) is
    strictly positive by construction, bit-exact dense for
    ``n_real <= sel``, equal to the signed formula in-design, and
    continuous at every crossing because an entering entry has BOTH
    ``exp(l) -> exp(phantom_logit)`` and occupancy ``theta -> 0``.
    """

    def test_reviewer_repro_finite_positive(self) -> None:
        # sel=1, two real entries below the phantom logit -> raw signed
        # denominator < 0 (the old pole / where-guard regime).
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
        # occupancy bound: theta = 1/2 each, bracket >= theta*(1-1/e)*ex
        # -> w <= (e/(e-1))/theta ~= 3.2 (the old where-guard's [1, 1] came
        # from a ZERO denominator instead)
        assert np.all(w <= 3.2)

    def test_njzjz_repro_three_entries(self) -> None:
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
        """OutisLi round 5: a boundary edge flipping the count 0 -> -1 must
        not jump the OTHER (deep-suppressed) entry's weight.

        sel=1; a fixed edge at logit -30 (below phantom_logit -20) and a
        crossing edge with raw pre-shift logit -30 entering through the
        smooth envelope: ``l_c = (raw + shift) * s - shift = -20 - 10 s``,
        slot weight ``s``.  Outside (s=0, edge absent, count 0) the fixed
        edge's weight is exactly 1.  The count-gated floor gave 0.00181599
        just inside (limiting jump -0.998); the occupancy denominator must
        converge to the outside value.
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

    def test_smooth_across_former_zero_crossing(self) -> None:
        """Sweep a logit through the raw denominator's zero crossing: the
        weights must stay finite and BOUNDED (<= 1/theta = n_real/sel),
        and their increments must SCALE with the sweep resolution -- the
        smoothness signature a pole cannot fake (at a pole, refining the
        grid does not shrink the largest step).
        """

        def _sweep(lo: float, hi: float, num: int) -> np.ndarray:
            outs = []
            for l2 in np.linspace(lo, hi, num):
                w = segment_softmax(
                    np.array([-21.0, float(l2)]),
                    np.array([0, 0]),
                    1,
                    phantom_count=np.array([-1.0]),
                    phantom_logit=-20.0,
                    slot_weight=np.ones(2),
                )
                assert np.all(np.isfinite(w))
                assert np.all(w >= 0.0)
                # occupancy bound: (e/(e-1))/theta ~= 3.2 here (theta=1/2)
                assert np.all(w <= 3.2)
                outs.append(w)
            return np.stack(outs)

        # D_raw(l) = exp(-21) + exp(l) - exp(-20) crosses zero at l = ln(
        # exp(-20) - exp(-21)) ~= -20.4587 (the LocalAtten sw-sweep pole
        # from the review, expressed directly in logit space).
        crossing = np.log(np.exp(-20.0) - np.exp(-21.0))
        coarse = _sweep(crossing - 0.5, crossing + 0.5, 201)
        step_coarse = np.abs(np.diff(coarse, axis=0)).max()
        # refine 10x: a smooth function's largest step shrinks ~10x; a pole
        # (or the old where-guard plateau jump) would keep an O(1) step.
        fine = _sweep(crossing - 0.5, crossing + 0.5, 2001)
        step_fine = np.abs(np.diff(fine, axis=0)).max()
        assert step_fine < 0.2 * step_coarse, (
            f"steps do not shrink under refinement (coarse {step_coarse:.4f} "
            f"-> fine {step_fine:.4f}): discontinuity or pole at the crossing"
        )

    def test_zero_phantom_count_below_phantom_exact_dense(self) -> None:
        """OutisLi review: ``phantom_count == 0`` means ``n_real == sel`` --
        no phantom term exists and the denominator is a plain positive
        softmax sum, so the output must be the EXACT dense softmax even
        when every logit sits far below ``phantom_logit`` (the always-on
        floor used to return ~0.0009 instead of 0.5 here).
        """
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
        """Count > 0 with all real logits below ``phantom_logit``: the
        denominator is positive (phantom terms only ADD), so the fixed-width
        dense softmax must be reproduced exactly -- the floor must not fire.
        """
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

    def test_float32_torch_backward_finite(self) -> None:
        """OutisLi review: with a tiny ``delta`` the floor's backward forms
        ``D / delta**2`` -> inf, and ``0 * inf = NaN`` poisons the gradients
        in float32 even though the forward is exact.  The gated safe-where
        construction must keep float32 autodiff finite and correct, in both
        the inactive (reviewer repro) and active (deep-deficit) regimes.
        """
        import torch

        # inactive-floor regime: logits far above phantom_logit
        data = torch.tensor(
            [20.0, 21.0], dtype=torch.float32, requires_grad=True, device="cpu"
        )
        ids = torch.tensor([0, 0], dtype=torch.int64, device="cpu")
        w = segment_softmax(
            data,
            ids,
            1,
            phantom_count=torch.tensor([-1.0], dtype=torch.float32, device="cpu"),
            phantom_logit=-20.0,
            slot_weight=torch.ones(2, dtype=torch.float32, device="cpu"),
        )
        v = torch.tensor([1.0, 2.0], device="cpu")
        (w * v).sum().backward()
        assert torch.all(torch.isfinite(data.grad))
        # analytic softmax-jacobian reference: g_i = w_i * (v_i - sum_j w_j v_j)
        # (the phantom term exp(-41) is negligible at float32 resolution)
        w64 = np.exp([20.0, 21.0] - np.float64(21.0))
        w64 = w64 / w64.sum()
        ref = w64 * (np.array([1.0, 2.0]) - (w64 * [1.0, 2.0]).sum())
        np.testing.assert_allclose(data.grad.numpy(), ref, rtol=1e-4)
        assert np.abs(ref).max() > 0.1  # nontrivial gradient, not all-zero

        # active-floor regime: signed denominator below the floor threshold
        data = torch.tensor(
            [-21.0, -21.0], dtype=torch.float32, requires_grad=True, device="cpu"
        )
        w = segment_softmax(
            data,
            ids,
            1,
            phantom_count=torch.tensor([-1.0], dtype=torch.float32, device="cpu"),
            phantom_logit=-20.0,
            slot_weight=torch.ones(2, dtype=torch.float32, device="cpu"),
        )
        (w * v).sum().backward()
        assert torch.all(torch.isfinite(data.grad))

    def test_float32_jax_backward_finite(self) -> None:
        """Same float32 autodiff guarantee through JAX (the reviewer
        reproduced the NaN gradient there as well).
        """
        jax = pytest.importorskip("jax")
        jnp = jax.numpy

        ids = np.array([0, 0], dtype=np.int64)
        v = np.array([1.0, 2.0], dtype=np.float32)

        def loss(x):
            w = segment_softmax(
                x,
                jnp.asarray(ids),
                1,
                phantom_count=jnp.asarray([-1.0], dtype=jnp.float32),
                phantom_logit=-20.0,
                slot_weight=jnp.ones(2, dtype=jnp.float32),
            )
            return (w * jnp.asarray(v)).sum()

        # inactive-floor regime (reviewer repro)
        g = jax.grad(loss)(jnp.asarray([20.0, 21.0], dtype=jnp.float32))
        assert np.all(np.isfinite(np.asarray(g)))
        w64 = np.exp([20.0, 21.0] - np.float64(21.0))
        w64 = w64 / w64.sum()
        ref = w64 * (np.array([1.0, 2.0]) - (w64 * [1.0, 2.0]).sum())
        np.testing.assert_allclose(np.asarray(g), ref, rtol=1e-4)
        # active-floor regime
        g = jax.grad(loss)(jnp.asarray([-21.0, -21.0], dtype=jnp.float32))
        assert np.all(np.isfinite(np.asarray(g)))

    def test_floor_does_not_disturb_dense_parity_regime(self) -> None:
        """In the in-design regime (all logits >= phantom_logit, count >= 0)
        the floor never fires (its gate excludes non-negative counts), so
        the fixed-width dense softmax is reproduced exactly.
        """
        rng = np.random.default_rng(3)
        data = rng.normal(size=7)  # normal-scale logits, shift 20 below
        seg = np.zeros(7, dtype=np.int64)
        w_floor = segment_softmax(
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
        np.testing.assert_allclose(w_floor, ref[:7], rtol=1e-12, atol=1e-15)


class TestSlotOccupancy:
    """Capped water-filling occupancy (the phantom-denominator slot model)."""

    @staticmethod
    def _h(t: np.ndarray) -> np.ndarray:
        # C1 plateau saturator: t(2 - t) below the plateau, 1 above
        return np.where(t >= 1.0, 1.0, t * (2.0 - t))

    @classmethod
    def _brute_force(cls, sw: np.ndarray, cap: float) -> np.ndarray:
        # bisection on the inverse water level u: sum h(sw * u) == cap
        if np.count_nonzero(sw) <= cap:
            return (sw > 0).astype(np.float64)
        lo, hi = 0.0, 2.0 * float(cap / max(sw.sum(), 1e-300))
        while cls._h(sw * hi).sum() < cap:
            hi *= 2.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if cls._h(sw * mid).sum() < cap:
                lo = mid
            else:
                hi = mid
        return cls._h(sw * hi)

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
                [self._brute_force(sw[:4], cap0), self._brute_force(sw[4:], cap1)]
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
        import torch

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
    """C1 regressions (OutisLi round 6): the denominator must carry no
    first-derivative jump at the below-phantom surface ``e == P`` or at the
    water-filling active-set transitions -- logits vary smoothly with
    coordinates, so a weight-gradient kink is a force discontinuity.
    """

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
        """FD slopes of BOTH weights w.r.t. the crossing logit agree across
        l = phantom_logit (the relu bracket jumped them by 1/theta = 2x).
        """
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

        seg = np.zeros(3, dtype=np.int64)
        cap = np.array([2.0])

        def dtheta(s: float, d: float = 1e-7) -> np.ndarray:
            hi = _slot_occupancy(np.array([1.0, 0.2, s + d]), seg, 1, cap)
            lo = _slot_occupancy(np.array([1.0, 0.2, s - d]), seg, 1, cap)
            return (hi - lo) / (2.0 * d)

        # the k*=1 <-> k*=0 transition sits near s ~ 0.40 for sw=[1, 0.2, s]
        def max_step(num: int) -> float:
            grid = np.linspace(0.2, 0.6, num)
            ds = np.stack([dtheta(float(s)) for s in grid])
            return float(np.abs(np.diff(ds, axis=0)).max())

        coarse = max_step(41)
        fine = max_step(401)
        assert fine < 0.3 * coarse, (
            f"theta derivative steps do not shrink under refinement "
            f"({coarse:.5f} -> {fine:.5f}): active-set transition is not C1"
        )


class TestFloat32HighLogitBackward:
    """OutisLi round 7: in-design HIGH logits (count >= 0) make
    ``ph_e = exp(phantom_logit - segment_max)`` subnormal in float32; a
    ``log(ex_t / ph_e)`` tail -- even with the numerator where-substituted
    -- overflows ``1 / ph_e`` (torch) or ``ph_e**2`` (jax) in the UNSELECTED
    branch's backward, and 0 * inf poisons the selected gradient.  The
    log-space chi must keep float32 gradients finite and exactly dense.
    """

    def test_torch_high_logits_backward_finite(self) -> None:
        import torch

        data = torch.tensor(
            [68.0, 69.0], dtype=torch.float32, requires_grad=True, device="cpu"
        )
        ids = torch.tensor([0, 0], dtype=torch.int64, device="cpu")
        w = segment_softmax(
            data,
            ids,
            1,
            phantom_count=torch.tensor([0.0], dtype=torch.float32, device="cpu"),
            phantom_logit=-20.0,
            slot_weight=torch.ones(2, dtype=torch.float32, device="cpu"),
        )
        v = torch.tensor([1.0, 2.0], device="cpu")
        (w * v).sum().backward()
        assert torch.all(torch.isfinite(data.grad))
        w64 = np.exp([68.0, 69.0] - np.float64(69.0))
        w64 = w64 / w64.sum()
        ref = w64 * (np.array([1.0, 2.0]) - (w64 * [1.0, 2.0]).sum())
        np.testing.assert_allclose(data.grad.numpy(), ref, rtol=1e-4)

    def test_jax_high_logits_backward_finite(self) -> None:
        jax = pytest.importorskip("jax")
        jnp = jax.numpy

        ids = np.array([0, 0], dtype=np.int64)
        v = np.array([1.0, 2.0], dtype=np.float32)

        def loss(x):
            w = segment_softmax(
                x,
                jnp.asarray(ids),
                1,
                phantom_count=jnp.asarray([0.0], dtype=jnp.float32),
                phantom_logit=-20.0,
                slot_weight=jnp.ones(2, dtype=jnp.float32),
            )
            return (w * jnp.asarray(v)).sum()

        # the reviewer's jax repro threshold: ph_e**2 underflows already here
        g = jax.grad(loss)(jnp.asarray([24.0, 25.0], dtype=jnp.float32))
        assert np.all(np.isfinite(np.asarray(g)))
        w64 = np.exp([24.0, 25.0] - np.float64(25.0))
        w64 = w64 / w64.sum()
        ref = w64 * (np.array([1.0, 2.0]) - (w64 * [1.0, 2.0]).sum())
        np.testing.assert_allclose(np.asarray(g), ref, rtol=1e-4)


class TestFloat32WaterFillingStability:
    """OutisLi round 8: the active-set selection must survive float32 weights
    spanning ordinary decades.  ``total - prefix`` suffix moments and the
    ``S**2 - Q*room`` discriminant are ill-conditioned subtractions; in
    float32 they rounded away a small positive discriminant, rejected the
    valid saturated cut, and returned theta violating the defining capacity
    equation (sum theta = 1.52 instead of 3.0 on the reviewer's repro).
    The selection now runs in float64 internally (comparison-only, so no
    gradient or export cost).
    """

    @staticmethod
    def _bisect_theta(sw: np.ndarray, cap: float) -> np.ndarray:
        def h(t):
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

    def test_reviewer_repro_float32(self) -> None:
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        sw = np.array([1.0, 0.1, 0.01, 5e-7], dtype=np.float32)
        seg = np.zeros(4, dtype=np.int64)
        theta = _slot_occupancy(sw, seg, 1, np.array([3.0], dtype=np.float32))
        ref = self._bisect_theta(sw.astype(np.float64), 3.0)
        # float64 bisection: [1, 1, 0.9999010, 0.0000990], sum 3.0; the old
        # float32 selection returned sum 1.5208207
        np.testing.assert_allclose(theta.astype(np.float64), ref, atol=1e-5)
        np.testing.assert_allclose(float(theta.sum()), 3.0, rtol=1e-5)

    def test_log_spaced_float32_weights_match_bisection(self) -> None:
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        rng = np.random.default_rng(17)
        for cap in (1.0, 2.0, 5.0):
            # weights log-spaced over 8 decades, the reviewer's failure mode
            sw = (10.0 ** rng.uniform(-8, 0, size=12)).astype(np.float32)
            seg = np.zeros(12, dtype=np.int64)
            theta = _slot_occupancy(sw, seg, 1, np.array([cap], dtype=np.float32))
            ref = self._bisect_theta(sw.astype(np.float64), cap)
            np.testing.assert_allclose(theta.astype(np.float64), ref, atol=1e-4)
            np.testing.assert_allclose(float(theta.sum()), cap, rtol=1e-4)

    def test_float32_forward_matches_float64_reference(self) -> None:
        """The reviewer's forward repro: float32 vs float64 evaluation of the
        same quantized inputs must agree (the broken selection gave 0.0612
        vs the 0.0792 reference through LocalAtten, ~23% error).
        """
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


class TestBlockDenseGraphAttention:
    """BlockDenseGraph and block_dense_softmax parity and edge cases."""

    def test_empty_edges_and_isolated_centers(self) -> None:
        from deepmd.dpmodel.neighbor.graph.attention import (
            block_dense_softmax,
            build_block_dense_graph,
        )

        # Zero active edges across 3 centers.
        dst = np.array([0, 1, 2, 0], dtype=np.int64)
        mask = np.zeros(4, dtype=bool)
        block = build_block_dense_graph(dst, mask, 3)
        x = np.ones((4, 5), dtype=np.float64)
        xb = block.gather(x)
        assert xb.shape == (3, 1, 5)
        np.testing.assert_array_equal(xb, 0.0)
        logits = np.zeros((3, 2, 1, 1), dtype=np.float64)
        w = block_dense_softmax(
            logits,
            block.valid,
            smooth=True,
            shift=20.0,
            sw_b=np.zeros((3, 1), dtype=np.float64),
            theta_b=np.zeros((3, 1), dtype=np.float64),
            free_b=np.full(3, 4.0, dtype=np.float64),
            degree=block.degree,
            sel=4,
        )
        assert np.all(np.isfinite(w))
        np.testing.assert_array_equal(w, 0.0)
        out = block.scatter_sum(xb)
        np.testing.assert_array_equal(out, np.zeros((4, 5), dtype=np.float64))

        # Zero nodes and zero edges.
        empty_dst = np.zeros(0, dtype=np.int64)
        empty_mask = np.zeros(0, dtype=bool)
        empty_block = build_block_dense_graph(empty_dst, empty_mask, 0)
        empty_out = empty_block.scatter_sum(
            empty_block.gather(np.zeros((0, 3), dtype=np.float64))
        )
        assert empty_out.shape == (0, 3)

    @pytest.mark.parametrize("smooth", [True, False])
    @pytest.mark.parametrize("sel", [2, 10])
    def test_block_dense_softmax_matches_segment_softmax(
        self, smooth: bool, sel: int
    ) -> None:
        from deepmd.dpmodel.neighbor.graph import (
            center_edge_pairs,
        )
        from deepmd.dpmodel.neighbor.graph.attention import (
            block_dense_softmax,
            build_block_dense_graph,
        )
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        rng = np.random.default_rng(101)
        # Unsorted dst with isolated center (center 1 has 0 active edges) and
        # non-uniform degrees [3, 0, 5, 1].
        dst = np.array([2, 0, 2, 1, 3, 2, 0, 2, 0, 2], dtype=np.int64)
        mask = np.array(
            [True, True, True, False, True, True, True, False, True, True], dtype=bool
        )
        n_total = 4
        e_tot = dst.size
        nh = 3
        q = rng.normal(size=(e_tot, nh, 4))
        k = rng.normal(size=(e_tot, nh, 4))
        sw = rng.uniform(0.05, 1.0, size=(e_tot,)) * mask

        # Reference via center_edge_pairs + segment_softmax.
        q_e, k_e, pm = center_edge_pairs(dst, mask, n_total)
        logits_ref = np.sum(q[q_e] * k[k_e], axis=-1)
        if smooth:
            sw_q = sw[q_e]
            sw_k = sw[k_e]
            logits_ref = (logits_ref + 20.0) * sw_q[:, None] * sw_k[:, None] - 20.0
            deg_q = segment_sum(mask.astype(np.int64), dst, n_total)[dst]
            w_ref = (
                segment_softmax(
                    logits_ref,
                    q_e,
                    e_tot,
                    mask=pm,
                    phantom_count=sel - deg_q,
                    phantom_logit=-20.0,
                    slot_weight=sw_k,
                )
                * sw_q[:, None]
                * sw_k[:, None]
            )
        else:
            w_ref = segment_softmax(logits_ref, q_e, e_tot, mask=pm)
        v = rng.normal(size=(e_tot, nh, 5))
        out_ref = segment_sum(w_ref[:, :, None] * v[k_e], q_e, e_tot)

        # Block-dense with cached theta/free_capacity.
        block = build_block_dense_graph(dst, mask, n_total, presorted=False)
        qb = np.transpose(block.gather(q), (0, 2, 1, 3))
        kb = np.transpose(block.gather(k), (0, 2, 1, 3))
        vb = np.transpose(block.gather(v), (0, 2, 1, 3))
        logits_b = np.matmul(qb, np.swapaxes(kb, -1, -2))
        cap = np.full((n_total,), float(sel), dtype=np.float64)
        theta_edge = _slot_occupancy(sw * mask, dst, n_total, cap)
        free_center = np.maximum(cap - segment_sum(theta_edge, dst, n_total), 0.0)
        w_b = block_dense_softmax(
            logits_b,
            block.valid,
            smooth=smooth,
            shift=20.0,
            sw_b=block.gather(sw),
            theta_b=block.gather(theta_edge) if smooth else None,
            free_b=free_center if smooth else None,
            degree=block.degree,
            sel=sel,
        )
        out_b = block.scatter_sum(np.transpose(np.matmul(w_b, vb), (0, 2, 1, 3)))
        np.testing.assert_allclose(out_b, out_ref, rtol=1e-12, atol=1e-12)

    def test_cached_theta_matches_uncached_segment_softmax(self) -> None:
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        rng = np.random.default_rng(7)
        dst = np.array([0, 0, 0, 0, 1, 1, 2], dtype=np.int64)
        mask = np.array([True, True, False, True, True, True, True], dtype=bool)
        sw = np.array([1.0, 0.2, 0.0, 0.01, 0.8, 0.9, 0.5], dtype=np.float64)
        logits = rng.normal(size=(7, 2)) - 20.0
        sel = 2
        n_total = 3
        deg = segment_sum(mask.astype(np.int64), dst, n_total)
        ref = segment_softmax(
            logits,
            dst,
            n_total,
            mask=mask,
            phantom_count=sel - deg,
            phantom_logit=-20.0,
            slot_weight=sw,
        )
        cap = np.full((n_total,), float(sel), dtype=np.float64)
        theta = _slot_occupancy(sw * mask, dst, n_total, cap)
        free = np.maximum(cap - segment_sum(theta, dst, n_total), 0.0)
        got = segment_softmax(
            logits,
            dst,
            n_total,
            mask=mask,
            phantom_count=sel - deg,
            phantom_logit=-20.0,
            theta=theta,
            free_capacity=free,
        )
        np.testing.assert_allclose(got, ref, rtol=0.0, atol=0.0)

    def test_block_dense_symbolic_trace_and_grad(self) -> None:
        import torch
        from torch.fx.experimental.proxy_tensor import (
            make_fx,
        )

        from deepmd.dpmodel.neighbor.graph.attention import (
            block_dense_softmax,
            build_block_dense_graph,
        )

        def fn(dst, mask, q, k, v, sw):
            block = build_block_dense_graph(dst, mask, 4, presorted=False)
            qb = block.gather(q)[:, None, :, :]
            kb = block.gather(k)[:, None, :, :]
            vb = block.gather(v)[:, None, :, :]
            logits = qb @ kb.transpose(-1, -2)
            w = block_dense_softmax(
                logits,
                block.valid,
                smooth=True,
                shift=20.0,
                sw_b=block.gather(sw),
                allow_masked_keys_in_smooth=False,
            )
            return block.scatter_sum((w @ vb)[:, 0, :, :])

        dst1 = torch.tensor([0, 0, 1, 2, 2, 2, 3, 3], dtype=torch.int64)
        mask1 = torch.tensor([True, True, True, True, True, False, True, True])
        q1 = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
        k1 = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
        v1 = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
        sw1 = torch.rand(8, dtype=torch.float64) * 0.8 + 0.1

        traced = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
            dst1, mask1, q1, k1, v1, sw1
        )
        # Evaluate on a different degree layout (dmax=4 instead of 2) and check grad.
        dst2 = torch.tensor([0, 0, 0, 0, 1, 2, 3, 3], dtype=torch.int64)
        mask2 = torch.ones(8, dtype=torch.bool)
        q2 = q1.detach().clone().requires_grad_(True)
        k2 = k1.detach().clone().requires_grad_(True)
        v2 = v1.detach().clone().requires_grad_(True)
        out_t = traced(dst2, mask2, q2, k2, v2, sw1)
        out_e = fn(dst2, mask2, q1, k1, v1, sw1)
        torch.testing.assert_close(out_t, out_e)
        g_t = torch.autograd.grad(out_t.sum(), (q2, k2, v2))
        g_e = torch.autograd.grad(out_e.sum(), (q1, k1, v1))
        for a, b in zip(g_t, g_e, strict=True):
            torch.testing.assert_close(a, b)

    @pytest.mark.parametrize("smooth", [True, False])
    def test_chunked_matches_unchunked_dpa1_and_repformers(
        self, monkeypatch, smooth: bool
    ) -> None:
        import torch

        from deepmd.dpmodel.descriptor.dpa2 import (
            RepformerArgs,
            RepinitArgs,
        )
        from deepmd.dpmodel.neighbor.graph import (
            NeighborGraph,
        )
        from deepmd.dpmodel.neighbor.graph import attention as attn_mod
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
        )
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )
        from deepmd.pt_expt.descriptor.dpa2 import (
            DescrptDPA2,
        )

        rng = np.random.default_rng(13)
        n = 8
        coord = rng.normal(size=(1, n, 3)) * 1.4
        atype = np.array([[0, 1, 0, 1, 0, 1, 0, 1]], dtype=np.int64)
        box = (np.eye(3) * 6.0).reshape(1, 9)
        ng_np = build_neighbor_graph(coord, atype, box, 4.0)
        ng = NeighborGraph(
            n_node=torch.from_numpy(np.asarray(ng_np.n_node)),
            edge_index=torch.from_numpy(np.asarray(ng_np.edge_index)),
            edge_vec=torch.from_numpy(np.asarray(ng_np.edge_vec)).requires_grad_(True),
            edge_mask=torch.from_numpy(np.asarray(ng_np.edge_mask)),
            destination_sorted=ng_np.destination_sorted,
        )
        atype_t = torch.from_numpy(atype.reshape(-1))

        dpa1 = DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[12],
            ntypes=2,
            neuron=[4, 8],
            axis_neuron=2,
            tebd_dim=4,
            attn=8,
            attn_layer=2,
            attn_dotr=True,
            smooth_type_embedding=smooth,
            precision="float64",
            seed=5,
        )
        dpa2 = DescrptDPA2(
            ntypes=2,
            repinit=RepinitArgs(
                rcut=4.0,
                rcut_smth=0.5,
                nsel=12,
                neuron=[4, 8],
                axis_neuron=2,
                tebd_dim=4,
            ),
            repformer=RepformerArgs(
                rcut=3.0,
                rcut_smth=0.5,
                nsel=6,
                nlayers=3,
                g1_dim=8,
                g2_dim=4,
                axis_neuron=2,
                update_g1_has_attn=True,
                update_g2_has_attn=True,
                update_h2=True,
                attn1_hidden=4,
                attn1_nhead=2,
                attn2_hidden=4,
                attn2_nhead=2,
                attn2_has_gate=True,
            ),
            smooth=smooth,
            precision="float64",
            seed=6,
        )

        # Unchunked reference
        from deepmd.dpmodel.descriptor import dpa1 as dpa1_mod
        from deepmd.dpmodel.descriptor import repformers as rep_mod

        dpa1_ref_batches: list[int] = []
        rep_ref_batches: list[int] = []
        orig_dpa1_softmax = dpa1_mod.block_dense_softmax
        orig_rep_softmax = rep_mod.block_dense_softmax

        def _spy_softmax(orig_fn, batches):
            def wrapper(logits, *args, **kwargs):
                batches.append(int(logits.shape[0]))
                return orig_fn(logits, *args, **kwargs)

            return wrapper

        with monkeypatch.context() as mp:
            mp.setattr(
                dpa1_mod,
                "block_dense_softmax",
                _spy_softmax(orig_dpa1_softmax, dpa1_ref_batches),
            )
            mp.setattr(
                rep_mod,
                "block_dense_softmax",
                _spy_softmax(orig_rep_softmax, rep_ref_batches),
            )
            out1_ref = dpa1.call_graph(ng, atype_t)
            grad1_ref = torch.autograd.grad(
                out1_ref.invariant.sum() + out1_ref.rot_mat.sum(),
                ng.edge_vec,
                retain_graph=True,
            )[0]
            out2_ref = dpa2.call_graph(ng, atype_t)
            grad2_ref = torch.autograd.grad(
                out2_ref.invariant.sum() + out2_ref.rot_mat.sum(),
                ng.edge_vec,
            )[0]
        assert dpa1_ref_batches == [n, n]
        assert rep_ref_batches == [n, n]

        # Force multi-chunk iteration (chunk size 1 center)
        dpa1_chk_batches: list[int] = []
        rep_chk_batches: list[int] = []
        monkeypatch.setattr(attn_mod, "_MAX_BLOCK_ELEMENTS", 1)
        monkeypatch.setattr(
            dpa1_mod,
            "block_dense_softmax",
            _spy_softmax(orig_dpa1_softmax, dpa1_chk_batches),
        )
        monkeypatch.setattr(
            rep_mod,
            "block_dense_softmax",
            _spy_softmax(orig_rep_softmax, rep_chk_batches),
        )
        out1_chk = dpa1.call_graph(ng, atype_t)
        grad1_chk = torch.autograd.grad(
            out1_chk.invariant.sum() + out1_chk.rot_mat.sum(),
            ng.edge_vec,
            retain_graph=True,
        )[0]
        out2_chk = dpa2.call_graph(ng, atype_t)
        grad2_chk = torch.autograd.grad(
            out2_chk.invariant.sum() + out2_chk.rot_mat.sum(),
            ng.edge_vec,
        )[0]

        assert len(dpa1_chk_batches) == n * 2
        assert all(b == 1 for b in dpa1_chk_batches)
        assert len(rep_chk_batches) == n * 2
        assert all(b == 1 for b in rep_chk_batches)

        torch.testing.assert_close(
            out1_chk.invariant, out1_ref.invariant, rtol=1e-13, atol=1e-13
        )
        torch.testing.assert_close(
            out1_chk.rot_mat, out1_ref.rot_mat, rtol=1e-13, atol=1e-13
        )
        torch.testing.assert_close(grad1_chk, grad1_ref, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(
            out2_chk.invariant, out2_ref.invariant, rtol=1e-13, atol=1e-13
        )
        torch.testing.assert_close(
            out2_chk.rot_mat, out2_ref.rot_mat, rtol=1e-13, atol=1e-13
        )
        torch.testing.assert_close(grad2_chk, grad2_ref, rtol=1e-13, atol=1e-13)

    @pytest.mark.parametrize("smooth", [True, False])
    def test_disproportionate_padding_fallback_matches_block_dense(
        self, monkeypatch, smooth: bool
    ) -> None:
        import torch

        from deepmd.dpmodel.descriptor import dpa1 as dpa1_mod
        from deepmd.dpmodel.descriptor import repformers as rep_mod
        from deepmd.dpmodel.descriptor.dpa2 import (
            RepformerArgs,
            RepinitArgs,
        )
        from deepmd.dpmodel.neighbor.graph import (
            NeighborGraph,
        )
        from deepmd.dpmodel.neighbor.graph import attention as attn_mod
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
        )
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )
        from deepmd.pt_expt.descriptor.dpa2 import (
            DescrptDPA2,
        )

        # Skewed graph: 4 centers form a dense cluster, 4 centers are isolated.
        rng = np.random.default_rng(19)
        coord = np.vstack(
            [
                rng.normal(size=(4, 3)) * 0.8,
                np.array(
                    [
                        [20.0, 0.0, 0.0],
                        [30.0, 0.0, 0.0],
                        [40.0, 0.0, 0.0],
                        [50.0, 0.0, 0.0],
                    ]
                ),
            ]
        )[None, :, :]
        atype = np.array([[0, 1, 0, 1, 0, 1, 0, 1]], dtype=np.int64)
        ng_np = build_neighbor_graph(coord, atype, None, 4.0)
        ng = NeighborGraph(
            n_node=torch.from_numpy(np.asarray(ng_np.n_node)),
            edge_index=torch.from_numpy(np.asarray(ng_np.edge_index)),
            edge_vec=torch.from_numpy(np.asarray(ng_np.edge_vec)).requires_grad_(True),
            edge_mask=torch.from_numpy(np.asarray(ng_np.edge_mask)),
            destination_sorted=ng_np.destination_sorted,
        )
        atype_t = torch.from_numpy(atype.reshape(-1))

        dpa1 = DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[12],
            ntypes=2,
            neuron=[4, 8],
            axis_neuron=2,
            tebd_dim=4,
            attn=8,
            attn_layer=2,
            attn_dotr=True,
            smooth_type_embedding=smooth,
            precision="float64",
            seed=11,
        )
        dpa2 = DescrptDPA2(
            ntypes=2,
            repinit=RepinitArgs(
                rcut=4.0,
                rcut_smth=0.5,
                nsel=12,
                neuron=[4, 8],
                axis_neuron=2,
                tebd_dim=4,
            ),
            repformer=RepformerArgs(
                rcut=3.0,
                rcut_smth=0.5,
                nsel=6,
                nlayers=3,
                g1_dim=8,
                g2_dim=4,
                axis_neuron=2,
                update_g1_has_attn=True,
                update_g2_has_attn=True,
                update_h2=True,
                attn1_hidden=4,
                attn1_nhead=2,
                attn2_hidden=4,
                attn2_nhead=2,
                attn2_has_gate=True,
            ),
            smooth=smooth,
            precision="float64",
            seed=12,
        )

        out1_ref = dpa1.call_graph(ng, atype_t)
        grad1_ref = torch.autograd.grad(
            out1_ref.invariant.sum() + out1_ref.rot_mat.sum(),
            ng.edge_vec,
            retain_graph=True,
        )[0]
        out2_ref = dpa2.call_graph(ng, atype_t)
        grad2_ref = torch.autograd.grad(
            out2_ref.invariant.sum() + out2_ref.rot_mat.sum(),
            ng.edge_vec,
        )[0]

        # Force try_build_block_dense_graph to take the pair fallback.
        monkeypatch.setattr(attn_mod, "_DISPROPORTIONATE_PAD_FLOOR", 1)
        monkeypatch.setattr(attn_mod, "_DISPROPORTIONATE_PAD_RATIO", 1)
        assert (
            attn_mod.try_build_block_dense_graph(
                ng.edge_index[1],
                ng.edge_mask,
                8,
                max_padded_ratio=1,
                max_padded_floor=1,
            )
            is None
        )

        # Ensure descriptors hit the pair path rather than block_dense_softmax.
        def _fail_block_dense(*args, **kwargs):
            raise AssertionError("expected disproportionate padding fallback")

        monkeypatch.setattr(dpa1_mod, "block_dense_softmax", _fail_block_dense)
        monkeypatch.setattr(rep_mod, "block_dense_softmax", _fail_block_dense)
        monkeypatch.setattr(
            dpa1_mod,
            "try_build_block_dense_graph",
            lambda *a, **kw: attn_mod.try_build_block_dense_graph(
                *a, max_padded_ratio=1, max_padded_floor=1, **kw
            ),
        )
        monkeypatch.setattr(
            rep_mod,
            "try_build_block_dense_graph",
            lambda *a, **kw: attn_mod.try_build_block_dense_graph(
                *a, max_padded_ratio=1, max_padded_floor=1, **kw
            ),
        )

        out1_fb = dpa1.call_graph(ng, atype_t)
        grad1_fb = torch.autograd.grad(
            out1_fb.invariant.sum() + out1_fb.rot_mat.sum(),
            ng.edge_vec,
            retain_graph=True,
        )[0]
        out2_fb = dpa2.call_graph(ng, atype_t)
        grad2_fb = torch.autograd.grad(
            out2_fb.invariant.sum() + out2_fb.rot_mat.sum(),
            ng.edge_vec,
        )[0]

        torch.testing.assert_close(
            out1_fb.invariant, out1_ref.invariant, rtol=1e-13, atol=1e-13
        )
        torch.testing.assert_close(
            out1_fb.rot_mat, out1_ref.rot_mat, rtol=1e-13, atol=1e-13
        )
        torch.testing.assert_close(grad1_fb, grad1_ref, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(
            out2_fb.invariant, out2_ref.invariant, rtol=1e-13, atol=1e-13
        )
        torch.testing.assert_close(
            out2_fb.rot_mat, out2_ref.rot_mat, rtol=1e-13, atol=1e-13
        )
        torch.testing.assert_close(grad2_fb, grad2_ref, rtol=1e-13, atol=1e-13)

    def test_block_center_chunk_size_accounts_for_channels(self, monkeypatch) -> None:
        from deepmd.dpmodel.neighbor.graph import attention as attn_mod

        x = np.zeros((10, 4), dtype=np.float64)
        monkeypatch.setattr(attn_mod, "_MAX_BLOCK_ELEMENTS", 10_000)
        # dmax=10, n_heads=1, channels=150 => per_center = 10*(10+150) = 1600 => chunk=6
        assert attn_mod.block_center_chunk_size(100, 10, 1, x, channels=150) == 6
        # Patching _MAX_BLOCK_ELEMENTS at call time reaches default max_elements=None.
        monkeypatch.setattr(attn_mod, "_MAX_BLOCK_ELEMENTS", 1)
        assert attn_mod.block_center_chunk_size(100, 10, 1, x, channels=150) == 1

    def test_block_dense_tf_function_tracing(self) -> None:
        tf = pytest.importorskip("tensorflow")

        from deepmd._vendors import ndtensorflow as ndtf
        from deepmd.dpmodel.neighbor.graph.attention import (
            block_center_chunk_size,
            block_dense_softmax,
            build_block_dense_graph,
            is_symbolic_tracing,
        )

        dst_np = np.array([0, 0, 1, 2, 2, 2], dtype=np.int64)
        mask_np = np.array([True, True, True, True, False, True], dtype=bool)
        q_np = np.ones((6, 4), dtype=np.float64)
        k_np = np.ones((6, 4), dtype=np.float64)
        v_np = np.arange(24, dtype=np.float64).reshape(6, 4)

        @tf.function
        def run_tf(dst_t, mask_t, q_t, k_t, v_t):
            dst = ndtf.asarray(dst_t)
            mask = ndtf.asarray(mask_t)
            q = ndtf.asarray(q_t)
            k = ndtf.asarray(k_t)
            v = ndtf.asarray(v_t)
            assert is_symbolic_tracing(dst)
            block = build_block_dense_graph(dst, mask, 3, presorted=False)
            assert block.dmax is None
            assert block_center_chunk_size(3, block.dmax, 1, q) == 3
            qb = block.gather(q)[:, None, :, :]
            kb = block.gather(k)[:, None, :, :]
            vb = block.gather(v)[:, None, :, :]
            logits = qb @ ndtf.permute_dims(kb, (0, 1, 3, 2))
            w = block_dense_softmax(logits, block.valid, smooth=False, shift=20.0)
            return block.scatter_sum((w @ vb)[:, 0, :, :]).unwrap()

        got = run_tf(
            tf.constant(dst_np),
            tf.constant(mask_np),
            tf.constant(q_np),
            tf.constant(k_np),
            tf.constant(v_np),
        ).numpy()
        block_np = build_block_dense_graph(dst_np, mask_np, 3, presorted=False)
        qb_np = block_np.gather(q_np)[:, None, :, :]
        kb_np = block_np.gather(k_np)[:, None, :, :]
        vb_np = block_np.gather(v_np)[:, None, :, :]
        w_np = block_dense_softmax(
            qb_np @ np.swapaxes(kb_np, -1, -2),
            block_np.valid,
            smooth=False,
            shift=20.0,
        )
        ref = block_np.scatter_sum((w_np @ vb_np)[:, 0, :, :])
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)

    def test_block_dense_jax_and_array_api_strict(self) -> None:
        jax = pytest.importorskip("jax")
        jnp = jax.numpy
        strict = pytest.importorskip("array_api_strict")

        from deepmd.dpmodel.neighbor.graph.attention import (
            block_dense_softmax,
            build_block_dense_graph,
        )
        from deepmd.dpmodel.neighbor.graph.segment import (
            _slot_occupancy,
        )

        rng = np.random.default_rng(29)
        dst_np = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
        mask_np = np.array([True, True, False, True, True, True], dtype=bool)
        sw_np = np.array([0.9, 0.4, 0.0, 1.0, 0.2, 0.7], dtype=np.float32)
        logits_np = rng.normal(size=(3, 2, 2, 2)).astype(np.float32)

        def run_backend(xp, make_arr):
            dst = make_arr(dst_np, xp.int64)
            mask = make_arr(mask_np, xp.bool)
            sw = make_arr(sw_np, xp.float32)
            block = build_block_dense_graph(dst, mask, 3, presorted=True)
            cap = xp.full((3,), 2.0, dtype=xp.float32)
            theta = _slot_occupancy(sw * xp.astype(mask, xp.float32), dst, 3, cap)
            free = xp.maximum(
                cap - segment_sum(theta, dst, 3), xp.zeros((3,), dtype=xp.float32)
            )
            w = block_dense_softmax(
                make_arr(logits_np, xp.float32),
                block.valid,
                smooth=True,
                shift=20.0,
                sw_b=block.gather(sw),
                theta_b=block.gather(theta),
                free_b=free,
                degree=block.degree,
                sel=2,
            )
            return block.scatter_sum(xp.sum(w, axis=1))

        ref = np.asarray(run_backend(np, lambda a, dt: np.asarray(a, dtype=dt)))
        got_strict = np.asarray(
            run_backend(strict, lambda a, dt: strict.asarray(a, dtype=dt))
        )
        np.testing.assert_allclose(got_strict, ref, rtol=1e-6, atol=1e-6)

        def jax_loss(sw_arr):
            dst = jnp.asarray(dst_np)
            mask = jnp.asarray(mask_np)
            block = build_block_dense_graph(dst, mask, 3, presorted=True)
            cap = jnp.full((3,), 2.0, dtype=jnp.float32)
            theta = _slot_occupancy(sw_arr * mask.astype(jnp.float32), dst, 3, cap)
            free = jnp.maximum(cap - segment_sum(theta, dst, 3), 0.0)
            w = block_dense_softmax(
                jnp.asarray(logits_np),
                block.valid,
                smooth=True,
                shift=20.0,
                sw_b=block.gather(sw_arr),
                theta_b=block.gather(theta),
                free_b=free,
                degree=block.degree,
                sel=2,
            )
            return jnp.sum(block.scatter_sum(jnp.sum(w, axis=1)))

        got_jax = float(jax_loss(jnp.asarray(sw_np)))
        np.testing.assert_allclose(got_jax, float(ref.sum()), rtol=1e-6, atol=1e-6)
        grad_jax = np.asarray(jax.grad(jax_loss)(jnp.asarray(sw_np)))
        assert np.all(np.isfinite(grad_jax))

    @pytest.mark.parametrize("smooth", [True, False])
    def test_array_api_strict_chunked_block_dense(
        self, monkeypatch, smooth: bool
    ) -> None:
        strict = pytest.importorskip("array_api_strict")

        from deepmd.dpmodel.descriptor import dpa1 as dpa1_mod
        from deepmd.dpmodel.descriptor import repformers as rep_mod
        from deepmd.dpmodel.descriptor.dpa2 import (
            RepformerArgs,
            RepinitArgs,
        )
        from deepmd.dpmodel.neighbor.graph import (
            NeighborGraph,
        )
        from deepmd.dpmodel.neighbor.graph import attention as attn_mod
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
            graph_from_dense_quartet,
        )

        from ...array_api_strict.descriptor.dpa1 import (
            DescrptDPA1 as StrictDPA1,
        )
        from ...array_api_strict.descriptor.dpa2 import (
            DescrptDPA2 as StrictDPA2,
        )

        # Standalone BlockDenseGraph chunked gather / scatter_extracted vs scatter_sum.
        dst_s = strict.asarray([0, 0, 1, 1, 2, 2], dtype=strict.int64)
        mask_s = strict.asarray([True, True, False, False, True, False])
        x_s = strict.reshape(strict.arange(12, dtype=strict.float64), (6, 2))
        for width in (None, 2):
            block = attn_mod.build_block_dense_graph(
                dst_s, mask_s, 3, presorted=True, static_nnei=width
            )
            full = block.gather(x_s)
            vals, idxs = [], []
            for c0 in range(3):
                gc = block.gather(x_s, c0, c0 + 1)
                assert strict.all(gc == full[c0 : c0 + 1, ...])
                vc, ic = block.extract_chunk_scatter(gc, c0, c0 + 1)
                vals.append(vc)
                if ic is not None:
                    idxs.append(ic)
            sc_ext = block.scatter_extracted(vals, idxs, x_s, x_s.shape[1:])
            sc_sum = block.scatter_sum(full)
            np.testing.assert_allclose(
                np.asarray(sc_ext), np.asarray(sc_sum), rtol=0.0, atol=0.0
            )

        rng = np.random.default_rng(31)
        n = 6
        coord = rng.normal(size=(1, n, 3)) * 1.4
        atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
        box = (np.eye(3) * 6.0).reshape(1, 9)
        ng_packed = build_neighbor_graph(coord, atype, box, 4.0)
        nlist = np.array(
            [
                [
                    [1, 2, -1],
                    [0, -1, -1],
                    [0, 3, 4],
                    [2, 5, -1],
                    [2, -1, -1],
                    [3, -1, -1],
                ]
            ],
            dtype=np.int64,
        )
        ng_static, _ = graph_from_dense_quartet(coord, atype, nlist, None)

        def _to_strict(g):
            return NeighborGraph(
                n_node=strict.asarray(np.asarray(g.n_node)),
                edge_index=strict.asarray(np.asarray(g.edge_index)),
                edge_vec=strict.asarray(np.asarray(g.edge_vec)),
                edge_mask=strict.asarray(np.asarray(g.edge_mask)),
                destination_sorted=g.destination_sorted,
            )

        atype_s = strict.asarray(atype.reshape(-1))
        dpa1 = StrictDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[12],
            ntypes=2,
            neuron=[4, 8],
            axis_neuron=2,
            tebd_dim=4,
            attn=8,
            attn_layer=2,
            attn_dotr=True,
            smooth_type_embedding=smooth,
            precision="float64",
            seed=5,
        )
        dpa2 = StrictDPA2(
            ntypes=2,
            repinit=RepinitArgs(
                rcut=4.0,
                rcut_smth=0.5,
                nsel=12,
                neuron=[4, 8],
                axis_neuron=2,
                tebd_dim=4,
            ),
            repformer=RepformerArgs(
                rcut=3.0,
                rcut_smth=0.5,
                nsel=6,
                nlayers=2,
                g1_dim=8,
                g2_dim=4,
                axis_neuron=2,
                update_g1_has_attn=True,
                update_g2_has_attn=True,
                update_h2=True,
                attn1_hidden=4,
                attn1_nhead=2,
                attn2_hidden=4,
                attn2_nhead=2,
                attn2_has_gate=True,
            ),
            smooth=smooth,
            precision="float64",
            seed=6,
        )

        orig_dpa1_softmax = dpa1_mod.block_dense_softmax
        orig_rep_softmax = rep_mod.block_dense_softmax

        def _spy_softmax(orig_fn, batches):
            def wrapper(logits, *args, **kwargs):
                batches.append(int(logits.shape[0]))
                return orig_fn(logits, *args, **kwargs)

            return wrapper

        for ng_raw, sn in ((ng_packed, None), (ng_static, 3)):
            ng_s = _to_strict(ng_raw)
            out1_ref = dpa1.call_graph(ng_s, atype_s, static_nnei=sn)
            out2_ref = dpa2.call_graph(ng_s, atype_s, static_nnei=sn)

            dpa1_batches: list[int] = []
            rep_batches: list[int] = []
            with monkeypatch.context() as mp:
                mp.setattr(attn_mod, "_MAX_BLOCK_ELEMENTS", 1)
                mp.setattr(
                    dpa1_mod,
                    "block_dense_softmax",
                    _spy_softmax(orig_dpa1_softmax, dpa1_batches),
                )
                mp.setattr(
                    rep_mod,
                    "block_dense_softmax",
                    _spy_softmax(orig_rep_softmax, rep_batches),
                )
                out1_chk = dpa1.call_graph(ng_s, atype_s, static_nnei=sn)
                out2_chk = dpa2.call_graph(ng_s, atype_s, static_nnei=sn)

            assert len(dpa1_batches) == n * 2
            assert all(b == 1 for b in dpa1_batches)
            assert len(rep_batches) == n
            assert all(b == 1 for b in rep_batches)
            np.testing.assert_allclose(
                np.asarray(out1_chk.invariant),
                np.asarray(out1_ref.invariant),
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                np.asarray(out1_chk.rot_mat),
                np.asarray(out1_ref.rot_mat),
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                np.asarray(out2_chk.invariant),
                np.asarray(out2_ref.invariant),
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                np.asarray(out2_chk.rot_mat),
                np.asarray(out2_ref.rot_mat),
                rtol=1e-12,
                atol=1e-12,
            )

    @pytest.mark.parametrize("smooth", [True, False])
    def test_empty_static_nnei_zero_neighbors(self, monkeypatch, smooth: bool) -> None:
        from deepmd.dpmodel.descriptor import dpa1 as dpa1_mod
        from deepmd.dpmodel.descriptor import repformers as rep_mod
        from deepmd.dpmodel.descriptor.dpa1 import (
            DescrptDPA1,
        )
        from deepmd.dpmodel.descriptor.dpa2 import (
            DescrptDPA2,
            RepformerArgs,
            RepinitArgs,
        )
        from deepmd.dpmodel.neighbor.graph import (
            graph_from_dense_quartet,
        )
        from deepmd.dpmodel.neighbor.graph.attention import (
            block_dense_softmax,
        )

        # Direct block_dense_softmax on zero-width key axis across all modes.
        logits = np.zeros((3, 2, 0, 0), dtype=np.float64)
        valid = np.zeros((3, 0), dtype=bool)
        sw_b = np.zeros((3, 0), dtype=np.float64)
        deg = np.zeros((3,), dtype=np.int64)
        for kw in (
            {"smooth": False},
            {"smooth": True, "sw_b": sw_b, "allow_masked_keys_in_smooth": True},
            {"smooth": True, "sw_b": sw_b, "vacant_count": np.full((3,), 4)},
            {
                "smooth": True,
                "sw_b": sw_b,
                "theta_b": np.zeros((3, 0), dtype=np.float64),
                "free_b": np.full((3,), 4.0, dtype=np.float64),
                "degree": deg,
                "sel": 4,
            },
            {"smooth": True, "sw_b": sw_b},
        ):
            w = block_dense_softmax(logits, valid, shift=20.0, **kw)
            assert w.shape == (3, 2, 0, 0)
            assert w.dtype == np.float64

        coord = np.zeros((1, 3, 3), dtype=np.float64)
        atype = np.array([[0, 1, 0]], dtype=np.int64)
        nlist = np.zeros((1, 3, 0), dtype=np.int64)
        ng, at = graph_from_dense_quartet(coord, atype, nlist, None)

        dpa1 = DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[12],
            ntypes=2,
            neuron=[4, 8],
            axis_neuron=2,
            tebd_dim=4,
            attn=8,
            attn_layer=2,
            attn_dotr=True,
            smooth_type_embedding=smooth,
            precision="float64",
            seed=5,
        )
        dpa2 = DescrptDPA2(
            ntypes=2,
            repinit=RepinitArgs(
                rcut=4.0,
                rcut_smth=0.5,
                nsel=12,
                neuron=[4, 8],
                axis_neuron=2,
                tebd_dim=4,
            ),
            repformer=RepformerArgs(
                rcut=3.0,
                rcut_smth=0.5,
                nsel=6,
                nlayers=2,
                g1_dim=8,
                g2_dim=4,
                axis_neuron=2,
                update_g1_has_attn=True,
                update_g2_has_attn=True,
                update_h2=True,
                attn1_hidden=4,
                attn1_nhead=2,
                attn2_hidden=4,
                attn2_nhead=2,
                attn2_has_gate=True,
            ),
            smooth=smooth,
            precision="float64",
            seed=6,
        )

        out1 = dpa1.call_graph(ng, at, static_nnei=0)
        out2 = dpa2.call_graph(ng, at, static_nnei=0)

        with monkeypatch.context() as mp:
            mp.setattr(dpa1_mod, "try_build_block_dense_graph", lambda *a, **kw: None)
            mp.setattr(rep_mod, "try_build_block_dense_graph", lambda *a, **kw: None)
            ref1 = dpa1.call_graph(ng, at, static_nnei=0)
            ref2 = dpa2.call_graph(ng, at, static_nnei=0)

        np.testing.assert_allclose(out1.invariant, ref1.invariant, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(out1.rot_mat, ref1.rot_mat, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(out2.invariant, ref2.invariant, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(out2.rot_mat, ref2.rot_mat, rtol=0.0, atol=0.0)
