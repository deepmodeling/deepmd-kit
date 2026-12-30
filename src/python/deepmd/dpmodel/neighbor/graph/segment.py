# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mask-aware segment reductions for Array API tensors.

Segment indices use int64 for PyTorch's indexed reductions.
"""

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_add_at,
    xp_maximum_at,
)


def segment_sum(data: Array, segment_ids: Array, num_segments: int) -> Array:
    """out[s] = sum of data[i] over i with segment_ids[i] == s. Shape
    ``(num_segments, *data.shape[1:])``; empty segments are zero.
    """
    xp = array_api_compat.array_namespace(data)
    out = xp.zeros(
        (num_segments, *tuple(data.shape[1:])),
        dtype=data.dtype,
        device=array_api_compat.device(data),
    )
    return xp_add_at(out, segment_ids, data)


def segment_mean(
    data: Array, segment_ids: Array, num_segments: int, *, counts: Array | None = None
) -> Array:
    """Average each segment and return zero for an empty segment.

    Optional precomputed counts have shape (num_segments,) and retain
    their own dtype in the division.
    """
    xp = array_api_compat.array_namespace(data)
    summed = segment_sum(data, segment_ids, num_segments)
    if counts is None:
        ones = xp.ones(
            (data.shape[0],), dtype=data.dtype, device=array_api_compat.device(data)
        )
        counts = segment_sum(ones, segment_ids, num_segments)
    safe = xp.where(counts == 0, xp.ones_like(counts), counts)
    shape = (num_segments,) + (1,) * (summed.ndim - 1)
    return summed / xp.reshape(safe, shape)


def segment_max(data: Array, segment_ids: Array, num_segments: int) -> Array:
    """out[s] = max of data[i] over i with segment_ids[i] == s.

    Shape ``(num_segments, *data.shape[1:])``; empty segments are ``-inf``
    (neutral element — callers guard with masks before consuming them).
    """
    xp = array_api_compat.array_namespace(data)
    out = xp.full(
        (num_segments, *tuple(data.shape[1:])),
        -xp.inf,
        dtype=data.dtype,
        device=array_api_compat.device(data),
    )
    return xp_maximum_at(out, segment_ids, data)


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
    dtype = xp.result_type(slot_weight.dtype, xp.float32)
    scale = xp.astype(threshold(lower + 1), dtype, copy=False)
    weight = xp.astype(slot_weight, dtype, copy=False)
    saturated = weight > scale
    weight = xp.where(saturated, xp.zeros_like(weight), weight) / scale
    s = segment_sum(weight, segment_ids, num_segments)
    q = segment_sum(weight * weight, segment_ids, num_segments)
    room = xp.astype(capacity - lower, dtype)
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


def _smooth_key_terms(
    data: Array, ex: Array, occupancy: Array, vacant_logit: float
) -> Array:
    """Return the denominator terms of smooth attention at binding capacity.

    Factor out each shifted exponential e. For d = log(e/P) below zero,
    (e - P) * (e/P)**(1/theta) / e equals
    expm1(d) * exp(d * (1 - theta) / theta). For d >= 0 the corresponding
    factor is -expm1(-d). Both forms use only nonpositive exponents, even
    when the vacant logit lies far above every logit in a full segment.
    """
    xp = array_api_compat.array_namespace(data)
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
    return ex * (theta + (1.0 - theta) * difference * correction)


def segment_softmax(
    data: Array,
    segment_ids: Array,
    num_segments: int,
    mask: Array | None = None,
    *,
    phantom_logit: float = 0.0,
    vacant_count: Array | None = None,
    occupancy: Array | None = None,
) -> Array:
    """Normalize logits independently in each segment.

    Parameters
    ----------
    data
        Logits with shape (n, *features).
    segment_ids
        Segment index of each entry with shape (n,).
    num_segments
        Number of segments.
    mask
        Optional boolean vector of active entries. Excluded entries have
        zero weight and contribute nothing to the denominator.
    phantom_logit
        Logit of a vacant slot.
    vacant_count
        Nonnegative number of fixed vacancies per segment or per segment
        and feature. These contribute only to the denominator.
    occupancy
        Fractional occupancy of each key with shape (n,) for full
        neighborhoods. Omit when every active key occupies one slot.

    Returns
    -------
    Array
        Weights with the shape of data, zero for fully masked segments.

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
    xp = array_api_compat.array_namespace(data)
    # Mask before exponentiation so an excluded logit cannot overflow.
    if mask is not None:
        mask_b = xp.reshape(mask, mask.shape + (1,) * (data.ndim - 1))
        data = xp.where(mask_b, data, xp.full_like(data, -xp.inf))
    seg_max = segment_max(data, segment_ids, num_segments)
    if vacant_count is not None:
        vacancies = xp.reshape(
            vacant_count, vacant_count.shape + (1,) * (seg_max.ndim - vacant_count.ndim)
        )
        seg_max = xp.where(
            vacancies > 0,
            xp.maximum(seg_max, xp.full_like(seg_max, phantom_logit)),
            seg_max,
        )
    # Empty and fully masked segments have no finite maximum.
    seg_max = xp.where(xp.isinf(seg_max), xp.zeros_like(seg_max), seg_max)
    shifted = data - xp.take(seg_max, segment_ids, axis=0)
    ex = xp.exp(shifted)
    terms = ex
    if occupancy is not None:
        theta = xp.astype(occupancy, data.dtype, copy=False)
        terms = _smooth_key_terms(data, ex, theta, phantom_logit)
    denom = segment_sum(terms, segment_ids, num_segments)
    if vacant_count is not None:
        # A full row can have every logit far below the vacant logit.
        # Exclude its absent term before exponentiation to avoid 0 * inf.
        shift = xp.where(vacancies > 0, phantom_logit - seg_max, xp.zeros_like(seg_max))
        denom = denom + xp.astype(vacancies, ex.dtype) * xp.exp(shift)
    denom_e = xp.take(denom, segment_ids, axis=0)
    safe = xp.where(denom_e > 0, denom_e, xp.ones_like(denom_e))
    return ex / safe
