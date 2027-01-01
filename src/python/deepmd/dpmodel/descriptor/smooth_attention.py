# SPDX-License-Identifier: LGPL-3.0-or-later
"""Continuous allocation of Repformer attention slots over full neighborhoods."""

from typing import (
    NamedTuple,
    Self,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_take_rows,
)
from deepmd.dpmodel.neighbor.graph.segment import (
    mask_logits,
    segment_softmax,
    segment_sum,
)


def slot_occupancy(
    slot_weight: Array,
    segment_ids: Array,
    num_segments: int,
    capacity: int,
) -> tuple[Array, Array]:
    """Per-entry fractional slot occupancy by C1 capped water-filling.

    Solves, independently per segment, ``theta_j = h(w_j * u)`` with the
    C1 plateau saturator ``h(t) = t * (2 - t)`` for ``t < 1`` and
    ``h(t) = 1`` for ``t >= 1``, and the largest inverse water level
    ``u >= 0`` such that ``sum_j theta_j <= capacity``.  Because
    ``h'(1) = 0``, both the per-entry saturation boundary and the
    water-filling transitions are C1 for positive weights. When the
    positive entries fit, each occupies one slot. Zero-weight entries
    occupy none.

    Parameters
    ----------
    slot_weight
        Non-negative per-entry weights (the smooth cutoff envelope ``sw``),
        with shape ``(n,)``.
    segment_ids
        Segment id of each entry (int64), with shape ``(n,)``.
    num_segments
        Number of segments.
    capacity
        Number of slots available to each segment.

    Returns
    -------
    theta : Array
        Per-entry occupancy in [0, 1] with shape (n,). At binding capacity,
        occupancy approaches zero as a weight vanishes.
    vacant : Array
        Empty slots per segment with shape (num_segments,).

    Notes
    -----
    At the threshold where the k-th largest positive weight saturates,
    every stronger weight occupies one slot. The total occupancy there
    is nondecreasing in k. Find the last threshold below capacity,
    then solve the quadratic for the remaining weights. With k saturated,
    S the sum of the remaining weights and Q the sum of their squares, the
    smaller root is (capacity - k) / (S + sqrt(S² - Q (capacity - k))).
    """
    xp = array_api_compat.array_namespace(slot_weight)
    device = array_api_compat.device(slot_weight)
    positive = slot_weight > 0.0
    counts = segment_sum(xp.ones_like(segment_ids), segment_ids, num_segments)
    n_pos = segment_sum(xp.astype(positive, counts.dtype), segment_ids, num_segments)
    binding = n_pos > capacity
    starts = xp.cumulative_sum(counts) - counts

    # Sort each segment by descending weight. Rank zero is a unit sentinel
    # for every nonbinding segment, including segments without any entries.
    by_weight = xp.argsort(slot_weight, descending=True, stable=True)
    by_segment = xp.argsort(xp.take(segment_ids, by_weight, axis=0), stable=True)
    order = xp.take(by_weight, by_segment, axis=0)
    sorted_weight = xp.concat(
        [
            xp.ones((1,), dtype=slot_weight.dtype, device=device),
            xp.take(slot_weight, order, axis=0),
        ]
    )

    def threshold(rank: Array) -> Array:
        index = xp.where(binding, starts + rank, xp.zeros_like(rank))
        return xp.take(xp.take(sorted_weight, index, axis=0), segment_ids, axis=0)

    # The active set depends only on comparisons. Evaluate its occupancy
    # in float64, with no subtraction of moments from other segments.
    lower = xp.zeros_like(n_pos)
    upper = xp.full_like(n_pos, capacity)
    sw64 = xp.astype(slot_weight, xp.float64, copy=False)
    for _ in range((capacity - 1).bit_length()):
        rank = (lower + upper + 1) // 2
        pivot = xp.astype(threshold(rank), xp.float64, copy=False)
        ratio = xp.minimum(sw64, pivot) / pivot
        occupied = segment_sum(ratio * (2.0 - ratio), segment_ids, num_segments)
        # Keep ties at the boundary in the quadratic. Equality can also
        # arise when a tiny positive tail rounds away after full slots.
        fits = occupied < capacity
        lower = xp.where(fits, rank, lower)
        upper = xp.where(fits, upper, rank)

    # Scaling by the largest unsaturated weight leaves occupancy unchanged.
    # It keeps the squared weights representable near the cutoff and avoids
    # evaluating the water level or its derivative at a singular scale.
    # Near a saturation threshold the discriminant is a small difference
    # of two moments. Retain the precision of the active-set calculation
    # so a tiny unsaturated tail also contributes to the slot derivatives.
    scale = xp.astype(threshold(lower + 1), xp.float64, copy=False)
    saturated = sw64 > scale
    weight = xp.where(saturated, xp.zeros_like(sw64), sw64) / scale
    s = segment_sum(weight, segment_ids, num_segments)
    q = segment_sum(weight * weight, segment_ids, num_segments)
    room = xp.astype(capacity - lower, xp.float64)
    disc = s * s - q * room
    # Guard square roots and divisors before evaluation. An infinite
    # derivative on an inactive branch can still produce a NaN gradient.
    one = xp.ones_like(s)
    valid = binding & (disc > 0.0)
    root = xp.where(valid, xp.sqrt(xp.where(valid, disc, one)), xp.zeros_like(s))
    level = room / xp.where(binding, s + root, one)
    t = weight * xp.take(level, segment_ids, axis=0)
    theta = xp.where(saturated | (t >= 1.0), xp.ones_like(t), t * (2.0 - t))
    theta = xp.where(
        xp.take(binding, segment_ids, axis=0),
        xp.astype(theta, slot_weight.dtype, copy=False),
        xp.astype(positive, slot_weight.dtype),
    )
    # Binding rows occupy every slot. Summing fractional occupancies
    # can leave a rounding residual amplified by a large vacancy logit.
    vacant = xp.maximum(capacity - n_pos, xp.zeros_like(n_pos))
    return theta, xp.astype(vacant, slot_weight.dtype)


def _denominator_weight(data: Array, occupancy: Array, vacant_logit: float) -> Array:
    """Weight key exponentials in the smooth attention denominator.

    Factor out each shifted exponential e. For d = log(e/P) below zero,
    (e - P) * (e/P)**(1/theta) / e equals
    expm1(d) * exp(d * (1 - theta) / theta). For d >= 0 the corresponding
    factor is -expm1(-d). Both forms use only nonpositive exponents, even
    when the vacant logit lies far above every logit in a full segment.
    """
    xp = array_api_compat.array_namespace(data)
    occupancy = xp.astype(occupancy, data.dtype, copy=False)
    theta = xp.reshape(occupancy, occupancy.shape + (1,) * (data.ndim - 1))
    delta = data - vacant_logit
    below = delta < 0.0
    difference = xp.expm1(xp.where(below, delta, -delta))
    # Only keys with positive occupancy contribute below the vacancy.
    # Exclude masked negative infinities before multiplying or dividing.
    active = below & (theta > 0.0) & xp.isfinite(delta)
    gap = xp.where(active, delta, xp.zeros_like(delta))
    t = xp.where(active, theta, xp.ones_like(delta))
    decay = xp.exp(gap * (1.0 - t) / t)
    correction = xp.where(below, xp.where(active, decay, xp.zeros_like(delta)), -1.0)
    return theta + (1.0 - theta) * difference * correction


class SmoothAttention(NamedTuple):
    """Cutoff envelopes and slot occupancy shared by all layers of a block."""

    key_switch: Array
    vacant_count: Array
    occupancy: Array | None = None
    query_switch: Array | None = None

    @classmethod
    def full(cls, sw: Array, dst: Array, n_total: int, capacity: int) -> Self:
        """Assign slots once per center, with zero switch on masked edges."""
        xp = array_api_compat.array_namespace(sw)
        sw = xp.astype(sw, xp.result_type(sw.dtype, xp.float32), copy=False)
        occupancy, vacant = slot_occupancy(sw, dst, n_total, capacity)
        return cls(sw, vacant, occupancy)

    def for_pairs(self, dst: Array, query: Array, key: Array) -> Self:
        """Each edge query sees all keys of its center, including itself."""
        return type(self)(
            xp_take_rows(self.key_switch, key),
            xp_take_rows(self.vacant_count, dst),
            None if self.occupancy is None else xp_take_rows(self.occupancy, key),
            xp_take_rows(self.key_switch, query),
        )

    def normalize(
        self, logits: Array, query: Array, mask: Array, n_queries: int, shift: float
    ) -> Array:
        """Apply the envelopes before and after the segmented softmax.

        Work relative to the vacant logit. Subtracting the shift before
        normalization would erase small but significant differences from
        that logit. Only the final switched weights fit in half precision.
        """
        xp = array_api_compat.array_namespace(logits)
        dtype = logits.dtype
        logits = (
            xp.astype(logits, xp.result_type(dtype, xp.float32), copy=False) + shift
        )
        if self.query_switch is not None:
            logits = logits * self.query_switch[:, None]
        logits = logits * self.key_switch[:, None]
        weights = self.weights(logits, query, n_queries, 0.0, mask)
        if self.query_switch is not None:
            weights = weights * self.query_switch[:, None]
        return xp.astype(weights * self.key_switch[:, None], dtype, copy=False)

    def weights(
        self,
        logits: Array,
        query: Array,
        n_queries: int,
        vacant_logit: float,
        mask: Array | None,
    ) -> Array:
        """Normalize already switched logits using their per-key slot fractions.

        Notes
        -----
        In smooth attention each entry occupies a fraction theta of one slot,
        computed by capped water-filling in slot_occupancy. Let e and P be
        exponentials of the entry and vacancy logits after the same shift.
        Each unused slot contributes P to the denominator. Each entry contributes

            B = theta * e + (1 - theta) * (e - P) * chi,

        where chi is 1 above P and (e/P)**(1/theta) below P, with a zero
        correction below P for theta = 0. At e = P both branches have value
        theta * P and slope 1 for positive theta. The second derivative may
        jump there. For 0 < a = e/P < 1, the minimum of
        (a - 1) * a**(1/theta - 1) occurs at a = 1 - theta. Consequently
        B >= theta * (1 - exp(-1)) * e, keeping the denominator positive
        even for overfull segments with logits below the vacancy logit.

        When the entries fit, positive weights occupy full slots, reproducing
        the fixed-width denominator. For logits at or above the vacancy logit
        the sum reduces to sum(e) + (capacity - degree) * P. An entry crossing
        the cutoff in a full row has e approaching P and theta approaching
        zero. Its contribution vanishes continuously, and the caller applies
        the cutoff weight again to the normalized output.
        """
        # A full neighborhood has no slot at zero switch. Such a key cannot
        # set the exponential shift for the occupied keys of the segment.
        weight = None
        if self.occupancy is not None:
            positive = self.key_switch > 0
            logits = mask_logits(logits, positive if mask is None else mask & positive)
            weight = _denominator_weight(logits, self.occupancy, vacant_logit)
            mask = None
        return segment_softmax(
            logits,
            query,
            n_queries,
            mask=mask,
            phantom_logit=vacant_logit,
            vacant_count=self.vacant_count,
            denominator_weight=weight,
        )
