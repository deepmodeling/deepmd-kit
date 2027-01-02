# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spatial candidate search and image ordering for bounded neighborhoods."""

from typing import (
    Any,
)

import array_api_compat

from deepmd.tensors.array_api import (
    Array,
    xp_hint_dynamic_size,
    xp_index_iota,
    xp_take_rows,
)

# The crossover between dense and cell searches depends on the backend
# and the image count. Thresholds count local atoms before extension.
_NUMPY_CPU_PERIODIC_CELL_LIST_THRESHOLD = 32
_NUMPY_CPU_NONPERIODIC_CELL_LIST_THRESHOLD = 256
_TORCH_CPU_PERIODIC_CELL_LIST_THRESHOLD = 32
_TORCH_CPU_NONPERIODIC_CELL_LIST_THRESHOLD = 2048
_TORCH_CUDA_PERIODIC_CELL_LIST_THRESHOLD = 1024
_TORCH_CUDA_NONPERIODIC_CELL_LIST_THRESHOLD = 8192

# Compact large periodic shells when sorting fewer images compensates
# for the additional masking and gather operations.
_NUMPY_CPU_PERIODIC_COMPACTION_THRESHOLD = 64
_TORCH_CPU_PERIODIC_COMPACTION_THRESHOLD = 256
_TORCH_CUDA_PERIODIC_COMPACTION_THRESHOLD = 262144

# A Cartesian cell width of at least ``rcut`` ensures that two atoms within the cutoff
# can differ by at most one cell in each direction.  Keeping the offsets as Python
# data avoids recreating the Cartesian product with backend-specific meshgrid APIs.
_NEIGHBOR_CELL_OFFSETS = tuple(
    (ii, jj, kk) for ii in (-1, 0, 1) for jj in (-1, 0, 1) for kk in (-1, 0, 1)
)

_INT32_MAX = 2**31 - 1


def supports_cell_list(coord: Array, nloc: Any, *, periodic: bool) -> bool:
    """Use a cell list only for a concrete size with a measured crossover.

    A symbolic local atom count stays on the dense path to avoid specializing
    the shape during tracing. Other devices and Array API namespaces also use
    dense search until their cell-list primitives have been validated.
    """
    if not isinstance(nloc, int) or coord.shape[0] == 0:
        return False
    if array_api_compat.is_numpy_array(coord):
        return nloc >= (
            _NUMPY_CPU_PERIODIC_CELL_LIST_THRESHOLD
            if periodic
            else _NUMPY_CPU_NONPERIODIC_CELL_LIST_THRESHOLD
        )
    if not array_api_compat.is_torch_array(coord):
        return False
    device = coord.device
    if device.type == "cpu":
        return nloc >= (
            _TORCH_CPU_PERIODIC_CELL_LIST_THRESHOLD
            if periodic
            else _TORCH_CPU_NONPERIODIC_CELL_LIST_THRESHOLD
        )
    if device.type == "cuda":
        return nloc >= (
            _TORCH_CUDA_PERIODIC_CELL_LIST_THRESHOLD
            if periodic
            else _TORCH_CUDA_NONPERIODIC_CELL_LIST_THRESHOLD
        )
    return False


def binned_pairs(
    coord: Array, types: Array, nloc: int, rcut: float, *, periodic: bool
) -> tuple[Array, Array, Array] | None:
    """Enumerate nearby image pairs when the backend favors a cell list."""
    if not supports_cell_list(coord, nloc, periodic=periodic):
        return None
    return cell_candidates(coord, types, nloc, rcut)


def _cell_key(cell: Array, dims: Array) -> Array:
    """Flatten Cartesian cell indices with the first axis varying fastest."""
    return cell[..., 0] + dims[0] * (cell[..., 1] + dims[1] * cell[..., 2])


def _neighbor_cell_pairs(
    coord: Array,
    atype: Array,
    nloc: int,
    rcut: float,
) -> tuple[Array, Array]:
    """Enumerate centers and extended atoms in neighboring Cartesian cells.

    Periodic images are explicit, so each center queries the 27 adjacent
    Cartesian cells. Sorted cell keys and ``searchsorted`` give
    the ranges of members. Expanding only those ranges uses O(N) candidate
    memory at constant density and preserves non-decreasing center order.
    """
    xp = array_api_compat.array_namespace(coord, atype)
    device = coord.device
    nframes, nall = atype.shape
    real_mask = atype >= 0
    # Subtraction and division each round both endpoints before floor.
    # Budget their error at the full coordinate span, and the error in
    # the distance test at the cutoff. Only candidate cells grow.
    eps = xp.finfo(coord.dtype).eps
    radius = rcut * (1.0 + 4 * eps)
    # Signed 64-bit keys encode the frame and three cell indices, followed
    # by a distinct sentinel key. Reserve a cell on each axis for the upper
    # boundary in case the radius rounds away at a large coordinate span.
    frame_bits = nframes.bit_length() if isinstance(nframes, int) else 31
    axis_bits = (63 - frame_bits) // 3
    spacing = max(4 * eps, 1.0 / ((1 << axis_bits) - 1))
    # Narrow candidate indices only if the full flattened axis fits.
    is_numpy = array_api_compat.is_numpy_array(coord)
    is_torch = array_api_compat.is_torch_array(coord)
    narrow_indices = (
        (is_numpy or is_torch)
        and isinstance(nframes, int)
        and isinstance(nall, int)
        and nframes * nall <= _INT32_MAX
    )
    internal_index_dtype = xp.int32 if narrow_indices else xp.int64
    # On CUDA the extra mask, nonzero and gather launches outweigh a
    # shorter sort until the periodic shell contains many more atoms.
    if is_numpy:
        compact = nloc >= _NUMPY_CPU_PERIODIC_COMPACTION_THRESHOLD
    elif is_torch and device.type == "cpu":
        compact = nloc >= _TORCH_CPU_PERIODIC_COMPACTION_THRESHOLD
    else:
        compact = (
            is_torch
            and device.type == "cuda"
            and rcut <= 6.0
            and nloc >= _TORCH_CUDA_PERIODIC_COMPACTION_THRESHOLD
        )
    compact_periodic_images = isinstance(nall, int) and nall > 2 * nloc and compact

    if compact_periodic_images:
        coord_flat = xp.reshape(coord, (nframes * nall, 3))
        # Periodic extension normally contains every atom in every adjacent box.
        # An image outside the expanded local Cartesian bounds cannot
        # neighbor any local center, so omit it from cell construction while
        # retaining its original extended index.  This reduces the usual 27*N
        # periodic sort to the central atoms plus a thin boundary shell.
        local_real_mask = real_mask[:, :nloc]
        local_coord = coord[:, :nloc, :]
        local_min = xp.min(
            xp.where(
                local_real_mask[..., None],
                local_coord,
                xp.full_like(local_coord, float("inf")),
            ),
            axis=1,
            keepdims=True,
        )
        local_max = xp.max(
            xp.where(
                local_real_mask[..., None],
                local_coord,
                xp.full_like(local_coord, float("-inf")),
            ),
            axis=1,
            keepdims=True,
        )
        has_local_real = xp.any(local_real_mask, axis=1, keepdims=True)
        zero_origin = xp.zeros_like(local_min)
        origin = xp.where(has_local_real[..., None], local_min - radius, zero_origin)
        upper = xp.where(has_local_real[..., None], local_max + radius, zero_origin)
        in_search_bounds = xp.all((coord >= origin) & (coord <= upper), axis=-1)
        search_mask = real_mask & in_search_bounds

        # Keep one pinned placeholder for an all-virtual frame so reductions over
        # the compact stream remain defined without a data-dependent Python branch.
        first_in_frame = (
            xp.arange(nall, dtype=internal_index_dtype, device=device)[None, :] == 0
        )
        search_mask = search_mask | (first_in_frame & ~has_local_real)
        (flat_selected,) = xp.nonzero(xp.reshape(search_mask, (-1,)))
        flat_selected = xp.reshape(flat_selected, (-1,))
        if not isinstance(flat_selected.shape[0], int):
            xp_hint_dynamic_size(flat_selected)
        selected_frame = flat_selected // nall
        selected_ext_index = flat_selected - selected_frame * nall
        if narrow_indices:
            selected_ext_index = xp.astype(selected_ext_index, xp.int32)
        selected_coord = xp_take_rows(coord_flat, flat_selected)
        selected_atype = xp_take_rows(xp.reshape(atype, (-1,)), flat_selected)
        selected_origin = xp_take_rows(xp.reshape(origin, (nframes, 3)), selected_frame)
        coord_for_binning = xp.where(
            selected_atype[:, None] >= 0, selected_coord, selected_origin
        )
        width = radius + spacing * xp.max(upper - origin, axis=(0, 1))
        cell = xp.astype(
            xp.floor((coord_for_binning - selected_origin) / width), xp.int64
        )
        center_coord_for_binning = xp.where(
            local_real_mask[..., None], local_coord, origin
        )
        center_cell = xp.astype(
            xp.floor((center_coord_for_binning - origin) / width), xp.int64
        )
        valid = selected_atype >= 0
    else:
        # Virtual atoms can carry arbitrary placeholder coordinates.  Pin them to
        # the per-frame real-atom origin so they do not expand or overflow the grid.
        real_coord = xp.where(
            real_mask[..., None],
            coord,
            xp.full_like(coord, float("inf")),
        )
        origin = xp.min(real_coord, axis=1, keepdims=True)
        has_real = xp.any(real_mask, axis=1, keepdims=True)
        origin = xp.where(has_real[..., None], origin, xp.zeros_like(origin))
        relative = xp.where(real_mask[..., None], coord, origin) - origin
        width = radius + spacing * xp.max(relative, axis=(0, 1))
        cell = xp.astype(xp.floor(relative / width), xp.int64)
        center_cell = cell[:, :nloc, :]
        valid = real_mask
        selected_ext_index = xp.broadcast_to(
            xp.arange(nall, dtype=internal_index_dtype, device=device)[None, :],
            (nframes, nall),
        )
    dims = xp.max(xp.reshape(cell, (-1, 3)), axis=0) + 1
    cells_per_frame = dims[0] * dims[1] * dims[2]
    frame_base = xp.arange(nframes, dtype=xp.int64, device=device) * cells_per_frame
    base = (
        xp_take_rows(frame_base, selected_frame)
        if compact_periodic_images
        else frame_base[:, None]
    )
    sentinel = cells_per_frame * nframes
    keys = xp.where(valid, _cell_key(cell, dims) + base, sentinel)
    flat_key = xp.reshape(keys, (-1,))
    order = xp.argsort(flat_key, stable=True)
    sorted_key = xp_take_rows(flat_key, order)
    sorted_ext_index = xp_take_rows(xp.reshape(selected_ext_index, (-1,)), order)

    # Query the 27 cells surrounding every local center.  Out-of-grid queries and
    # virtual centers get key -1; searchsorted then returns an empty interval.
    # Materialize offsets on the input device without retaining device storage.
    offsets = xp.asarray(_NEIGHBOR_CELL_OFFSETS, dtype=xp.int64, device=device)
    query_cell = center_cell[:, :, None, :] + offsets[None, None, :, :]
    in_bounds = xp.all(
        (query_cell >= 0) & (query_cell < dims[None, None, None, :]), axis=-1
    )
    in_bounds = in_bounds & (atype[:, :nloc, None] >= 0)
    query_key = _cell_key(query_cell, dims) + frame_base[:, None, None]
    query_key = xp.where(in_bounds, query_key, xp.full_like(query_key, -1))
    query_key = xp.reshape(query_key, (-1,))

    starts = xp.astype(xp.searchsorted(sorted_key, query_key, side="left"), xp.int64)
    ends = xp.astype(xp.searchsorted(sorted_key, query_key, side="right"), xp.int64)
    counts = ends - starts

    # Expand each cell query into its actual members.  The candidate length is
    # data-dependent; traced namespaces retain the cumulative-sum iota fallback
    # because ``arange`` can not consume an unbacked symbolic size portably.
    # Query IDs only range over ``27 * ncenters``.  Use 32-bit values when that
    # static range permits, then widen the much smaller filtered center stream
    # before selection; this cuts several full-candidate index temporaries in half.
    query_count = query_key.shape[0]
    query_index_dtype = (
        xp.int32
        if narrow_indices and isinstance(query_count, int) and query_count <= _INT32_MAX
        else xp.int64
    )
    query_ids = xp.repeat(
        xp.arange(query_count, dtype=query_index_dtype, device=device), counts
    )
    if not isinstance(query_ids.shape[0], int):
        xp_hint_dynamic_size(query_ids)
    query_output_start = xp.cumulative_sum(counts) - counts
    candidate_count = query_ids.shape[0]
    use_int32_candidate_positions = (
        narrow_indices
        and isinstance(candidate_count, int)
        and candidate_count <= _INT32_MAX
    )
    if use_int32_candidate_positions:
        query_output_start = xp.astype(query_output_start, xp.int32)
        candidate_iota = xp.arange(candidate_count, dtype=xp.int32, device=device)
        candidate_starts = xp.astype(starts, xp.int32)
    else:
        candidate_iota = xp_index_iota(query_ids)
        candidate_starts = starts
    # Within each query the output and member positions have the same stride.
    query_offset = candidate_starts - query_output_start
    sorted_position = candidate_iota + xp_take_rows(query_offset, query_ids)
    neighbor_ext = xp_take_rows(sorted_ext_index, sorted_position)
    return query_ids // len(_NEIGHBOR_CELL_OFFSETS), neighbor_ext


def cell_candidates(
    coord: Array,
    atype: Array,
    nloc: int,
    rcut: float,
) -> tuple[Array, Array, Array]:
    """Keep non-self pairs within cutoff in non-decreasing center order."""
    xp = array_api_compat.array_namespace(coord, atype)
    nframes, nall = atype.shape
    coord = xp.reshape(coord, (nframes, nall, 3))
    center, neighbor_ext = _neighbor_cell_pairs(coord, atype, nloc, rcut)
    coord_flat = xp.reshape(coord, (nframes * nall, 3))
    frame = center // nloc
    center_index = center + frame * (nall - nloc)
    neighbor_index = frame * nall + neighbor_ext
    diff = xp_take_rows(coord_flat, neighbor_index) - xp_take_rows(
        coord_flat, center_index
    )
    # Use the same norm as dense selection for both cutoff
    # and ordering.  Sorting squared distances can distinguish values that round
    # to the same norm, changing the stable order of symmetry-equivalent images.
    distance = xp.linalg.vector_norm(diff, axis=-1)
    keep_mask = (neighbor_index != center_index) & (distance <= rcut)
    (keep,) = xp.nonzero(keep_mask)
    keep = xp.reshape(keep, (-1,))
    if not isinstance(keep.shape[0], int):
        xp_hint_dynamic_size(keep)
    center = xp.astype(xp_take_rows(center, keep), xp.int64, copy=False)
    neighbor_ext = xp.astype(xp_take_rows(neighbor_ext, keep), xp.int64, copy=False)
    return center, neighbor_ext, xp_take_rows(distance, keep)


def order_by_image(
    center: Array, image: Array, distance: Array
) -> tuple[Array, Array, Array]:
    """Give equidistant candidates the same tie order as dense search.

    Spatial queries visit adjacent cells first. A stable distance sort
    within each center must resolve ties by the extended image index.
    """
    xp = array_api_compat.array_namespace(image)
    order = xp.argsort(image, stable=True)
    return (
        xp_take_rows(center, order),
        xp_take_rows(image, order),
        xp_take_rows(distance, order),
    )
