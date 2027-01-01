# SPDX-License-Identifier: LGPL-3.0-or-later
"""Flat, frame-major CUDA searches for the NVALCHEMI neighbor strategy.

The preparation kernel computes frame offsets, detects virtual atoms,
wraps coordinates and calculates reciprocal cells and image bounds in FP64.
For small and medium frames it also counts neighbors. A second kernel
fills the CSR directly. Large frames and extreme-aspect cells use the
Toolkit-Ops matrix search with adaptive capacity and a fused CUDA decode.
The dispatch layer handles batches that require a padded search.
"""

from __future__ import (
    annotations,
)

from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import torch

from deepmd.atomistic.cell import (
    image_translations,
    normalize_coord,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.selection import (
    finalize_neighbor_graph,
)
from deepmd.execution.geometry.candidates import (
    full_image_mask,
    image_search_radius,
    search_tensors,
)
from deepmd.execution.geometry.csr import (
    order_full_neighbors,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.execution.search.nvalchemi_availability import (
    is_nv_available,
)
from deepmd.execution.search.nvalchemi_matrix import (
    batch_neighbor_matrix,
    matrix_candidates,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )

__all__ = [
    "build_single_frame_graph_nv",
    "has_ragged_kernels",
    "rectangular_image_pairs",
    "supports_flat_nv_search",
    "try_build_flat_neighbor_graph_nv",
    "within_native_frame_limit",
]


@cache
def has_ragged_kernels() -> bool:
    """Check all kernels registered by the native ragged search library."""
    from deepmd.execution.kernels.matching.registration import (
        has_op,
    )

    return all(
        has_op(name, "cuda", allow_composite=False)
        for name in (
            "ragged_neighbor_counts",
            "ragged_neighbor_edges",
            "neighbor_matrix_offsets",
            "neighbor_matrix_edges",
        )
    )


# The CPU metadata returned by ragged_neighbor_counts encodes the search
# mode and independent input failures as integers.
_MATRIX_OR_EMPTY = 0
_INVALID_CELL_OR_SHIFT, _COUNT_MISMATCH, _NEGATIVE_COUNT = 1, 2, 4


class _SearchResult(NamedTuple):
    """Destination-major ragged edges and optional periodic image data."""

    edge_index: torch.Tensor
    edge_vec: torch.Tensor | None
    mask: torch.Tensor
    rows: torch.Tensor
    count: int
    batch: torch.Tensor
    winding: torch.Tensor | None
    shift: torch.Tensor | None
    frame: torch.Tensor | None

    @classmethod
    def from_kernel(
        cls,
        payload: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ],
        *,
        rows: torch.Tensor,
        count: int,
        batch: torch.Tensor,
        winding: torch.Tensor | None,
        with_images: bool,
    ) -> _SearchResult:
        """Keep displacements or the image data needed to reconstruct them."""
        index, vectors, mask, shifts, frames = payload
        winding = winding if with_images else None
        return cls(
            edge_index=index,
            edge_vec=None if with_images else vectors,
            mask=mask,
            rows=rows,
            count=count,
            batch=batch,
            winding=winding,
            shift=shifts if shifts.ndim == 2 else None,
            frame=frames if shifts.ndim == 2 else None,
        )


def _reconstruct_differentiable_edge_vec(
    coord_flat: torch.Tensor,
    cell: torch.Tensor | None,
    pairs: _SearchResult,
) -> torch.Tensor:
    """Recompute ``edge_vec`` differentiably with respect to ``coord`` and ``box``."""
    if cell is not None and pairs.winding is not None:
        # Subtracting lattice shifts in FP64 preserves integer wrap counts
        # beyond the FP32 limit of 2^24 and differentiates both operands.
        batch_idx_i64 = pairs.batch.to(torch.int64)
        coord_d = coord_flat.to(torch.float64)
        cell_d = cell.to(torch.float64)
        cell_per_atom_d = cell_d.index_select(0, batch_idx_i64)
        coord_norm_grad = (
            coord_d - (pairs.winding.unsqueeze(1) @ cell_per_atom_d).squeeze(1)
        ).to(dtype=coord_flat.dtype)
    else:
        coord_norm_grad = coord_flat

    src_valid, dst_valid = pairs.edge_index[:, : pairs.count]
    images = coord_norm_grad.index_select(0, src_valid)
    if cell is not None:
        assert pairs.shift is not None and pairs.frame is not None
        cell_e = cell.index_select(0, pairs.frame)
        images = images + image_translations(pairs.shift, cell_e)

    ev_valid = images - coord_norm_grad.index_select(0, dst_valid)
    guard = coord_flat.new_zeros((pairs.edge_index.shape[1] - pairs.count, 3))
    return torch.cat([ev_valid, guard], dim=0)


def _search_and_decode_nv_matrix(
    coord_norm: torch.Tensor,
    cell_detached: torch.Tensor | None,
    batch_idx: torch.Tensor,
    batch_ptr: torch.Tensor,
    shift_range: torch.Tensor | None,
    num_half_shifts: torch.Tensor | None,
    widest: int,
    max_half_sh: int,
    rcut: float,
    with_images: bool,
    winding: torch.Tensor | None = None,
) -> _SearchResult:
    """Run ``nvalchemiops`` directly on flat ragged atoms and unpack via fused CUDA."""
    neighbor_matrix, num_neighbors, shifts_mat, row_ptr, e_valid = (
        batch_neighbor_matrix(
            coord_norm,
            cell_detached,
            batch_idx,
            batch_ptr,
            widest,
            rcut,
            with_rows=True,
            shift_range=shift_range,
            num_half_shifts=num_half_shifts,
            max_half_sh=max_half_sh,
        )
    )
    assert row_ptr is not None
    payload = torch.ops.deepmd.neighbor_matrix_edges(
        neighbor_matrix,
        num_neighbors,
        shifts_mat,
        row_ptr,
        coord_norm,
        cell_detached,
        batch_idx,
        int(e_valid),
        with_images,
    )
    return _SearchResult.from_kernel(
        payload,
        rows=row_ptr,
        count=int(e_valid),
        batch=batch_idx,
        winding=winding,
        with_images=with_images,
    )


def within_native_frame_limit(natoms: int, *, periodic: bool) -> bool:
    """Check the native single-frame width before allocating search storage.

    The count kernel also checks the image stencil for thin and skew cells.
    Batched searches use their own limits.
    """
    return natoms <= (512 if periodic else 1024)


def supports_flat_nv_search(
    coord: torch.Tensor,
    atype: torch.Tensor,
    cell: torch.Tensor | None,
    rcut: float,
    *,
    allow_matrix: bool = True,
) -> bool:
    """Check search eligibility before extracting physical nodes on the device."""
    device = coord.device
    return (
        is_nvidia(device)
        and rcut > 0.0
        and coord.dtype in (torch.float32, torch.float64)
        and atype.dtype in (torch.int32, torch.int64)
        and atype.device == device
        and (cell is None or cell.device == device)
        and has_ragged_kernels()
        and (not allow_matrix or is_nv_available(device))
    )


def _search_pairs(
    coord_flat: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    cell: torch.Tensor | None,
    rcut: float,
    with_images: bool,
    *,
    allow_matrix: bool = True,
) -> _SearchResult | None:
    """Run the native search or decode a Toolkit-Ops matrix when requested."""
    if (
        n_node.dtype not in (torch.int32, torch.int64)
        or n_node.device != coord_flat.device
        or not supports_flat_nv_search(
            coord_flat, atype, cell, rcut, allow_matrix=allow_matrix
        )
    ):
        return None
    periodic = cell is not None
    cell_detached = cell.detach().contiguous() if cell is not None else None
    (
        meta_t,
        batch_idx,
        batch_ptr,
        coord_norm,
        wrap_shift_raw,
        shift_range_raw,
        num_half_shifts_raw,
        cell_bound_raw,
        row_ptr,
    ) = torch.ops.deepmd.ragged_neighbor_counts(
        coord_flat.detach(),
        atype.reshape(-1),
        n_node,
        cell_detached,
        rcut,
        with_images,
    )

    wrap_shift = wrap_shift_raw if periodic else None
    shift_range = shift_range_raw if periodic else None
    num_half_shifts = num_half_shifts_raw if periodic else None
    cell_bound = cell_bound_raw if periodic else None

    widest, has_phantom, _, search, bad_flag, max_half_sh, e_valid = meta_t.tolist()
    if bad_flag & _NEGATIVE_COUNT:
        raise RuntimeError("NV graph requires nonnegative per-frame node counts")
    if bad_flag & _COUNT_MISMATCH:
        raise RuntimeError(
            f"NV graph requires sum(n_node) to match the {len(coord_flat)} coordinates"
        )
    if has_phantom or bad_flag & _INVALID_CELL_OR_SHIFT:
        return None

    # Empty batches finish validation before the count pass selects a search.
    if search == _MATRIX_OR_EMPTY and coord_flat.shape[0]:
        if not allow_matrix:
            return None
        return _search_and_decode_nv_matrix(
            coord_norm,
            cell_detached,
            batch_idx,
            batch_ptr,
            shift_range,
            num_half_shifts,
            int(widest),
            int(max_half_sh),
            rcut,
            with_images,
            winding=wrap_shift,
        )

    payload = torch.ops.deepmd.ragged_neighbor_edges(
        coord_norm,
        batch_idx,
        batch_ptr,
        cell_detached,
        shift_range,
        cell_bound,
        row_ptr,
        rcut,
        int(e_valid),
        with_images,
    )
    return _SearchResult.from_kernel(
        payload,
        rows=row_ptr,
        count=int(e_valid),
        batch=batch_idx,
        winding=wrap_shift,
        with_images=with_images,
    )


def rectangular_image_pairs(
    centers: torch.Tensor,
    types: torch.Tensor,
    cell: torch.Tensor | None,
    radius: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return candidate images on the original padded axis of wrapped frames."""
    nf, width = types.shape
    count = types.new_full((nf,), width, dtype=torch.int64)
    result = _search_pairs(centers.reshape(-1, 3), types, count, cell, radius, True)
    if result is not None:
        return _image_pairs(result)
    # The native count detects padding. Search occupied rows only and
    # restore the original slots when the native flat layout cannot apply.
    rows = matrix_candidates(centers, types, cell, radius)
    return rows.dst, rows.src, rows.shifts


def _image_pairs(
    result: _SearchResult,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Undo any internal wrapping relative to the supplied positions."""
    src, dst = result.edge_index[:, : result.count]
    if result.winding is None:
        images = src.new_zeros((result.count, 3))
    else:
        assert result.winding is not None and result.shift is not None
        winding = result.winding.long()
        images = result.shift.long() + winding[dst] - winding[src]
    return dst, src, images


def build_single_frame_graph_nv(
    coord: torch.Tensor,
    types: torch.Tensor,
    node_index: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: PairExclusions | None,
    *,
    with_csr: bool,
) -> NeighborGraph:
    """Decode a detached single-frame NV matrix directly on its physical axis."""
    # Both wrapping and the order of (r_j + shift) - r_i in the matrix
    # search affect cutoff ties. Normalize before selecting physical slots.
    cell = box.reshape(1, 3, 3).contiguous() if box is not None else None
    positions = coord.reshape(1, -1, 3)
    if cell is not None:
        positions = normalize_coord(positions, cell)
    positions = positions.reshape(-1, 3)
    n = node_index.numel()
    if n != positions.shape[0]:
        positions = positions.index_select(0, node_index)

    # One nonempty frame needs no scan to determine its width or offsets.
    pairs = _search_and_decode_nv_matrix(
        *search_tensors(positions.contiguous(), cell),
        node_index.new_zeros(n, dtype=torch.int32),
        torch.arange(2, device=coord.device, dtype=torch.int32) * n,
        shift_range=None,
        num_half_shifts=None,
        widest=n,
        max_half_sh=0,
        rcut=image_search_radius(rcut, coord.dtype, cell),
        with_images=cell is not None,
    )
    return _finalize_graph(
        node_index.new_full((1,), n),
        pairs,
        positions,
        cell,
        rcut,
        types,
        pair_excl,
        with_csr=with_csr,
    )


def try_build_flat_neighbor_graph_nv(
    coord: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: PairExclusions | None,
    *,
    with_csr: bool,
) -> NeighborGraph | None:
    """Build on the flat axis or let the caller reuse its original layout."""
    coord_flat = coord.reshape(-1, 3)
    cell = box.reshape(len(n_node), 3, 3) if box is not None else None
    need_grad = bool(
        torch.is_grad_enabled()
        and (coord_flat.requires_grad or (cell is not None and cell.requires_grad))
    )

    radius = image_search_radius(rcut, coord.dtype, cell)
    points, lattice = search_tensors(coord_flat, cell)
    pairs = _search_pairs(
        points, atype, n_node, lattice, radius, need_grad or cell is not None
    )
    if pairs is None:
        return None
    return _finalize_graph(
        n_node.to(torch.int64),
        pairs,
        coord_flat,
        cell,
        rcut,
        atype,
        pair_excl,
        with_csr=with_csr,
    )


def _finalize_graph(
    n_node: torch.Tensor,
    pairs: _SearchResult,
    coord: torch.Tensor,
    cell: torch.Tensor | None,
    rcut: float,
    atype: torch.Tensor,
    pair_excl: PairExclusions | None,
    *,
    with_csr: bool,
) -> NeighborGraph:
    edge_vec = pairs.edge_vec
    if edge_vec is None:
        edge_vec = _reconstruct_differentiable_edge_vec(coord, cell, pairs)
    keep = full_image_mask(edge_vec[: pairs.count], cell, pairs.shift, rcut)
    graph = NeighborGraph(
        n_node=n_node,
        edge_index=pairs.edge_index,
        edge_vec=edge_vec,
        edge_mask=torch.cat((keep, pairs.mask[pairs.count :])),
    )
    return finalize_neighbor_graph(
        order_full_neighbors(graph, len(pairs.rows) - 1),
        len(pairs.rows) - 1,
        atype=atype,
        pair_excl=pair_excl,
        compact=False,
        with_csr=with_csr,
        canonicalize=with_csr and pair_excl is None,
    )
