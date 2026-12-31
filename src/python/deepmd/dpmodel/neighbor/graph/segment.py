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


def mask_logits(data: Array, mask: Array) -> Array:
    """Suppress inactive entries before computing softmax or its normalizer."""
    xp = array_api_compat.array_namespace(data)
    active = xp.reshape(mask, mask.shape + (1,) * (data.ndim - 1))
    return xp.where(active, data, xp.full_like(data, -xp.inf))


def segment_softmax(
    data: Array,
    segment_ids: Array,
    num_segments: int,
    mask: Array | None = None,
    *,
    phantom_logit: float = 0.0,
    vacant_count: Array | None = None,
    denominator_weight: Array | None = None,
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
    denominator_weight
        Optional nonnegative multipliers on the exponentials in the
        denominator, broadcastable to the shape of data.

    Returns
    -------
    Array
        Weights with the shape of data, zero for fully masked segments.
    """
    xp = array_api_compat.array_namespace(data)
    if mask is not None:
        data = mask_logits(data, mask)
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
    terms = ex if denominator_weight is None else ex * denominator_weight
    denom = segment_sum(terms, segment_ids, num_segments)
    if vacant_count is not None:
        # A full row can have every logit far below the vacant logit.
        # Exclude its absent term before exponentiation to avoid 0 * inf.
        shift = xp.where(vacancies > 0, phantom_logit - seg_max, xp.zeros_like(seg_max))
        denom = denom + xp.astype(vacancies, ex.dtype) * xp.exp(shift)
    denom_e = xp.take(denom, segment_ids, axis=0)
    safe = xp.where(denom_e > 0, denom_e, xp.ones_like(denom_e))
    return ex / safe
