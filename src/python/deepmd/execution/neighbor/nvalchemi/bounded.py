# SPDX-License-Identifier: LGPL-3.0-or-later
"""Toolkit-Ops (``nvalchemiops``) neighbor-list strategy.

A :class:`~deepmd.dpmodel.neighbor.neighbor_list.NeighborList` implementation that
builds the extended representation ``(extended_coord, extended_atype, nlist,
mapping)`` or ranked image edges using the device-resident neighbor-list kernels
in ``nvalchemiops``.

Toolkit-Ops returns a dense ``[total_atoms, max_neighbors]`` neighbor matrix over
the flattened batch of real atoms. Candidates follow the canonical bounded image
order (distance, lattice shell, lexicographic shift, owner) whenever row order
or a neighbor quota can bind. The search runs on detached coordinates, while
image positions are rebuilt from the wrapped differentiable coordinates and
cells so force and virial gradients propagate unchanged.
"""

from __future__ import (
    annotations,
)

import torch

from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)
from deepmd.execution.neighbor.edge_list import (
    image_offsets,
    rank_image_rows,
    select_image_edges,
)
from deepmd.execution.neighbor.nvalchemi.search import (
    neighbor_matrix_edges,
    nv_search_matrix,
)


class NvNeighborList(NeighborList):
    """Build bounded neighborhoods with Toolkit-Ops on the coordinate device.

    Periodic frames share each shifted ghost among all centers that use it.
    Non-periodic frames contain only local atoms.
    """

    def _build(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rcut: float,
        sel: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return canonically ranked candidate rows with width ``sum(sel)``."""
        limit = sum(sel)
        centers, cell, dst, src, shift, counts, width = _nv_candidates(
            coord, atype, box, rcut, limit
        )
        # Ranking is discrete. The extended representation reconstructs only
        # the selected unique images from differentiable centers and cells.
        with torch.no_grad():
            ids, slots = rank_image_rows(
                _nv_images(centers, cell, dst, src, shift),
                shift,
                counts,
                rcut,
                limit,
                destination_sorted=True,
                width=width,
            )
        return _selected_to_extended_inputs(
            coord=centers,
            atype=atype,
            cell=cell,
            limit=limit,
            dst=dst.index_select(0, ids),
            src=src.index_select(0, ids),
            shift=None if shift is None else shift.index_select(0, ids),
            slot=slots,
        )

    def ranked_edges(
        self,
        coords: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rcut: float,
        sel: list[int],
        *,
        mixed_types: bool = True,
        require_order: bool = True,
    ) -> ImageEdges:
        """Select real Toolkit-Ops images in canonical distance-shift-owner order."""
        centers, cell, dst, src, shift, counts, width = _nv_candidates(
            coords, atype, box, rcut, sum(sel)
        )
        return select_image_edges(
            _nv_images(centers, cell, dst, src, shift),
            shift,
            counts,
            rcut,
            sel,
            destination_sorted=True,
            mixed_types=mixed_types,
            require_order=require_order,
            width=width,
        )


def _nv_candidates(
    coords: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    limit: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    int,
]:
    """Search real atoms with Toolkit-Ops and lift endpoints to the batch axis.

    Excluding phantom sites (``atype < 0``) before the search prevents padded
    frames from inflating matrix width or introducing masked holes into
    unsaturated candidate rows.
    """
    nf, nloc = atype.shape[:2]
    coords = coords.reshape(nf, nloc, 3)
    node_index = None
    empty = not limit or not atype.numel()
    if not empty and bool((atype < 0).any()):
        node_index = torch.nonzero(atype.reshape(-1) >= 0, as_tuple=False).flatten()
        empty = not node_index.numel()
    if empty:
        indices = atype.new_empty(0, dtype=torch.int64)
        cell = None if box is None else box.reshape(nf, 3, 3).to(coords)
        if cell is not None and nf and nloc:
            coords = normalize_coord(coords, cell)
        return coords, cell, indices, indices, None, indices, 0

    centers, cell, matrix, counts, shifts = nv_search_matrix(
        coords, box, rcut, start_capacity=limit, node_index=node_index
    )
    dst, src, shift = neighbor_matrix_edges(matrix, counts, shifts, node_index)
    return (
        centers,
        cell,
        dst,
        src,
        shift if cell is not None else None,
        counts.to(torch.int64, copy=False),
        matrix.shape[1],
    )


def _nv_images(
    centers: torch.Tensor,
    cell: torch.Tensor | None,
    dst: torch.Tensor,
    src: torch.Tensor,
    shift: torch.Tensor | None,
) -> ImageEdges:
    """Use the candidate image in the host frame of each center."""
    nloc = centers.shape[1]
    positions = centers.reshape(-1, 3)
    source = positions.index_select(0, src)
    if shift is not None:
        assert cell is not None
        source = source + image_offsets(shift, cell, dst // nloc)
    return ImageEdges(positions, dst, src, source)


def _selected_to_extended_inputs(
    *,
    coord: torch.Tensor,
    atype: torch.Tensor,
    cell: torch.Tensor | None,
    limit: int,
    dst: torch.Tensor,
    src: torch.Tensor,
    shift: torch.Tensor | None,
    slot: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert selected flat edges and slots into compact extended inputs.

    Local atoms occupy ``[0, nloc)`` in each frame; unique selected shifted
    images ``(frame, src_local, shift)`` are materialized once as ghost atoms
    from differentiable ``coord`` and ``cell``.
    """
    nf, nloc = coord.shape[:2]
    device = coord.device
    dtype = coord.dtype
    local_mapping = (
        torch.arange(nloc, dtype=torch.int64, device=device).unsqueeze(0).expand(nf, -1)
    )
    nlist = torch.full((nf, nloc, limit), -1, dtype=torch.int64, device=device)
    if not dst.numel():
        return coord, atype, nlist, local_mapping

    frame_idx = dst // nloc
    center_idx = dst % nloc
    src_local = src % nloc

    if shift is None:
        nlist[frame_idx, center_idx, slot] = src_local
        return coord, atype, nlist, local_mapping

    shift = shift.to(torch.int64)
    zero_shift = torch.all(shift == 0, dim=1)
    direct = torch.nonzero(zero_shift, as_tuple=False).flatten()
    if direct.numel():
        nlist[
            frame_idx.index_select(0, direct),
            center_idx.index_select(0, direct),
            slot.index_select(0, direct),
        ] = src_local.index_select(0, direct)

    shifted = torch.nonzero(~zero_shift, as_tuple=False).flatten()
    if not shifted.numel():
        return coord, atype, nlist, local_mapping
    if cell is None:
        raise RuntimeError("Non-periodic Toolkit-Ops neighbor list returned shifts.")

    # Materialize each unique shifted image once per frame and redirect all
    # selected neighbor slots referencing it to its compact ghost index.
    shifted_frames = frame_idx.index_select(0, shifted)
    shifted_centers = center_idx.index_select(0, shifted)
    shifted_src = src_local.index_select(0, shifted)
    shifted_slots = slot.index_select(0, shifted)
    ghost_keys = torch.cat(
        [
            shifted_frames.unsqueeze(1),
            shifted_src.unsqueeze(1),
            shift.index_select(0, shifted),
        ],
        dim=1,
    )
    unique_keys, inverse = torch.unique(ghost_keys, dim=0, return_inverse=True)
    ghost_frame = unique_keys[:, 0].to(dtype=torch.int64)
    ghost_src = unique_keys[:, 1].to(dtype=torch.int64)
    ghost_shift = unique_keys[:, 2:]

    ghost_count = torch.bincount(ghost_frame, minlength=nf)
    max_extra = int(ghost_count.max().item())
    order = torch.argsort(ghost_frame)
    sorted_frame = ghost_frame.index_select(0, order)
    frame_start = torch.cumsum(ghost_count, dim=0) - ghost_count
    sorted_rank = torch.arange(
        unique_keys.shape[0], dtype=torch.int64, device=device
    ) - frame_start.index_select(0, sorted_frame)
    ghost_rank = torch.empty_like(sorted_rank)
    ghost_rank[order] = sorted_rank
    ghost_index = nloc + ghost_rank

    extended_coord = torch.zeros((nf, nloc + max_extra, 3), dtype=dtype, device=device)
    extended_atype = torch.full(
        (nf, nloc + max_extra), -1, dtype=atype.dtype, device=device
    )
    mapping = torch.zeros((nf, nloc + max_extra), dtype=torch.int64, device=device)
    extended_coord[:, :nloc] = coord
    extended_atype[:, :nloc] = atype
    mapping[:, :nloc] = local_mapping

    shift_cart = image_offsets(ghost_shift, cell, ghost_frame)
    extended_coord[ghost_frame, ghost_index] = (
        coord[ghost_frame, ghost_src] + shift_cart
    )
    extended_atype[ghost_frame, ghost_index] = atype[ghost_frame, ghost_src]
    mapping[ghost_frame, ghost_index] = ghost_src

    nlist[shifted_frames, shifted_centers, shifted_slots] = ghost_index.index_select(
        0, inverse
    )
    return extended_coord, extended_atype, nlist, mapping
