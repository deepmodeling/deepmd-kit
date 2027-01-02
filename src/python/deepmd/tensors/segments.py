# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame boundaries, stable grouping and mask-aware segment reductions."""

from typing import (
    TYPE_CHECKING,
)

import array_api_compat
import numpy as np

from deepmd.tensors.array_api import (
    Array,
    xp_add_at,
    xp_hint_dynamic_size,
    xp_index_iota,
    xp_maximum_at,
    xp_take_rows,
)

if TYPE_CHECKING:
    import torch

type OffsetArray = np.ndarray | torch.Tensor


def check_frame_counts(natoms: int, *, negative: bool, mismatch: bool) -> None:
    """Check packed frame counts using the search's host-side validation flags."""
    if negative:
        raise ValueError("Ragged batches require nonnegative frame counts.")
    if mismatch:
        raise ValueError(
            f"Invalid sum(n_node): frame counts do not sum to {natoms} atoms."
        )


def check_offsets(
    offsets: OffsetArray, name: str, total: int | None, count: int
) -> None:
    """Check all boundaries before indexing concatenated rows."""
    if count < 1:
        raise ValueError(f"{name} must describe at least one frame")
    if offsets.shape != (count + 1,):
        raise ValueError(f"{name} must have {count + 1} entries, got {offsets.shape}")
    message = f"{name} must be nondecreasing integers starting at 0"
    if total is not None:
        message += f" and ending at {total}"
    if isinstance(offsets, np.ndarray):
        if (
            offsets.dtype.kind not in "iu"
            or offsets[0] != 0
            or (total is not None and offsets[-1] != total)
            or np.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError(message)
        return
    import torch

    if offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError(message)
    if offsets.device.type != "meta":
        # Check the complete boundary vector once, before any segment is used.
        valid = (offsets[0] == 0) & (offsets[1:] >= offsets[:-1]).all()
        if total is not None:
            valid = valid & (offsets[-1] == total)
        torch._check_tensor_all_with(ValueError, valid, lambda: message)


def segments(
    offsets: OffsetArray | None, indices: slice | np.ndarray
) -> tuple[slice | OffsetArray | None, OffsetArray | None]:
    """Gather concatenated rows and retain repeated and zero-length segments."""
    if offsets is None:
        return None, None
    if (
        isinstance(offsets, np.ndarray)
        and isinstance(indices, slice)
        and indices.step in (None, 1)
    ):
        first, stop, _ = indices.indices(len(offsets) - 1)
        if first >= stop:
            raise ValueError("Expected at least one frame")
        span = slice(offsets[first], offsets[stop])
        return span, offsets[first : stop + 1] - offsets[first]
    starts = offsets[:-1][indices]
    sizes = offsets[1:][indices] - starts
    if isinstance(offsets, np.ndarray):
        sizes = sizes.astype(np.int64, copy=False)
        starts = starts.astype(np.int64, copy=False)
        boundaries = np.cumsum(np.r_[0, sizes])
        index = np.arange(boundaries[-1], dtype=np.int64) + np.repeat(
            starts - boundaries[:-1], sizes
        )
    else:
        import torch

        boundaries = torch.cat((offsets[:1], sizes.cumsum(0)))
        shifts = torch.repeat_interleave(starts - boundaries[:-1], sizes)
        index = (
            torch.arange(len(shifts), device=offsets.device, dtype=torch.int64) + shifts
        )
    return index, boundaries


def expand_ranges(stop: Array, count: Array) -> tuple[Array, Array]:
    """Enumerate consecutive indices from a sequence of variable-length rows.

    Parameters
    ----------
    stop : Array
        Exclusive end index of each row with shape (R,) and dtype int64.
    count : Array
        Number of entries per row with shape (R,) and dtype int64.

    Returns
    -------
    row : Array
        Row indices with shape (P,), where P is the sum of the counts.
    index : Array
        Corresponding indices with shape (P,). Row i contributes the range
        ``[stop[i] - count[i], stop[i])`` in ascending order.
    """
    xp = array_api_compat.array_namespace(count)
    row = xp.repeat(xp_index_iota(count), count)
    xp_hint_dynamic_size(row)
    # Translate flat positions to source indices with one offset per row.
    offset = stop - xp.cumulative_sum(count)
    return row, xp_index_iota(row) + xp_take_rows(offset, row)


def masked_endpoint_csr(
    endpoint: Array, edge_mask: Array | None, n_nodes: int, *, presorted: bool = False
) -> tuple[Array, Array]:
    """Group active edges by one endpoint, keeping masked slots beyond all rows.

    A sorted input has ascending endpoints and a contiguous masked suffix.
    The permutation has the native index width of the sorting operation.
    """
    xp = array_api_compat.array_namespace(endpoint)
    device = endpoint.device
    # A constant sentinel leaves the node count symbolic during export. Sorting
    # 32-bit keys on CUDA does not restrict the width of the edge permutation.
    dtype = endpoint.dtype
    if array_api_compat.is_torch_array(endpoint) and n_nodes < xp.iinfo(xp.int32).max:
        dtype = xp.int32
    keys = xp.astype(endpoint, dtype, copy=False)
    if edge_mask is not None:
        keys = xp.where(edge_mask, keys, xp.iinfo(dtype).max)
    if presorted:
        ordered = keys
        order = xp.arange(endpoint.shape[0], dtype=endpoint.dtype, device=device)
    elif array_api_compat.is_torch_array(endpoint):
        ordered, order = keys.sort(stable=True)
    else:
        order = xp.argsort(keys, stable=True)
        ordered = xp.take(keys, order, axis=0)
    boundaries = xp.arange(n_nodes + 1, dtype=dtype, device=device)
    rows = xp.searchsorted(ordered, boundaries, side="left")
    return order, xp.astype(rows, xp.int64, copy=False)


def segment_sum(data: Array, segment_ids: Array, num_segments: int) -> Array:
    """out[s] = sum of data[i] over i with segment_ids[i] == s. Shape
    ``(num_segments, *data.shape[1:])``; empty segments are zero.
    """
    xp = array_api_compat.array_namespace(data)
    out = xp.zeros(
        (num_segments, *tuple(data.shape[1:])),
        dtype=data.dtype,
        device=data.device,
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
        ones = xp.ones((data.shape[0],), dtype=data.dtype, device=data.device)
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
        device=data.device,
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
