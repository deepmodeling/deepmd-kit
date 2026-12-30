# SPDX-License-Identifier: LGPL-3.0-or-later
"""Toolkit-Ops (``nvalchemiops``) neighbor-list strategy.

A :class:`~deepmd.dpmodel.neighbor.neighbor_list.NeighborList` implementation that
builds the extended representation ``(extended_coord, extended_atype, nlist,
mapping)`` using the device-resident neighbor-list kernels in ``nvalchemiops``.

Toolkit-Ops returns a dense ``[total_atoms, max_neighbors]`` neighbor matrix over
the flattened batch. The matrix is converted to the DeePMD extended-atom contract
by materializing each unique ghost ``(frame, src_local, shift)`` once. Candidates
are ranked by distance whenever the total or per-type limits can discard
neighbors. The search is non-differentiable and runs on
detached coordinates, while ``extended_coord`` is rebuilt from the input
coordinates so force and virial gradients propagate unchanged.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    rank_candidate_rows,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.execution.neighbor.edge_list import (
    image_offsets,
    real_atom_edge_mask,
)
from deepmd.execution.neighbor.nvalchemi.runtime import (
    input_device_context,
)
from deepmd.execution.neighbor.nvalchemi.search import (
    neighbor_matrix_edges,
    nv_search_matrix,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )


def nv_requires_ranking(capacity: int, sel: list[int]) -> bool:
    """Rank Toolkit-Ops candidates only if a total or per-type limit can bind."""
    return capacity > sum(sel) or len(sel) > 1


class NvNeighborList(NeighborList):
    """Neighbor-list strategy using the ``nvalchemiops`` kernels.

    Implements the :class:`~deepmd.dpmodel.neighbor.neighbor_list.NeighborList`
    interface on torch tensors; the search runs on the device of the input
    coordinates. Periodic inputs materialize shifted ghost atoms; non-periodic
    inputs keep only local atoms.
    """

    def build(
        self,
        coord: Any,
        atype: Any,
        box: Any,
        rcut: float,
        sel: list[int],
        *,
        pair_excl: PairExcludeMask | None = None,
    ) -> tuple[Any, Any, Any, Any]:
        """Build the extended system and neighbor list.

        See :meth:`deepmd.dpmodel.neighbor.neighbor_list.NeighborList.build`. The
        returned ``nlist`` has width ``sum(sel)`` and retains the nearest neighbors.

        Parameters
        ----------
        pair_excl : PairExcludeMask or None, optional
            When provided, excluded type pairs are erased from the returned
            neighbor list (entries set to ``-1``) by
            :func:`~deepmd.dpmodel.neighbor.nlist.apply_pair_exclusion_nlist`.
            Search and exclusion run on the input device, either CPU or CUDA.
        """
        device = coord.device
        nf, nloc = atype.shape[:2]
        target_neighbors = int(sum(sel))
        coord = coord.reshape(nf, nloc, 3)
        coord, cell, neighbor_matrix, num_neighbors, shifts = nv_search_matrix(
            coord, box, rcut, start_capacity=target_neighbors
        )

        with input_device_context(device):
            extended_coord, extended_atype, mapping, nlist = _matrix_to_extended_inputs(
                coord=coord,
                atype=atype,
                cell=cell,
                nloc=nloc,
                neighbor_matrix=neighbor_matrix,
                num_neighbors=num_neighbors,
                shifts=shifts,
            )
            if nv_requires_ranking(nlist.shape[-1], sel):
                nlist = _truncate_to_sel_compiled(
                    extended_coord, nlist, target_neighbors, float(rcut)
                )
            if pair_excl is not None:
                from deepmd.dpmodel.neighbor.nlist import (
                    apply_pair_exclusion_nlist,
                )

                nlist = apply_pair_exclusion_nlist(nlist, extended_atype, pair_excl)
            return extended_coord, extended_atype, nlist, mapping

    def ranked_edges(
        self,
        coords: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rcut: float,
        sel: list[int],
    ) -> tuple[ImageEdges, torch.Tensor | None]:
        """Gather Toolkit-Ops candidates in their original matrix order."""
        limit = sum(sel)
        if not atype.numel() or not limit:
            empty = atype.new_empty(0, dtype=torch.long)
            centers = coords.reshape(-1, 3)
            return ImageEdges(centers, empty, empty, centers[:0]), None
        centers, cell, matrix, counts, shifts = nv_search_matrix(
            coords, box, rcut, start_capacity=limit
        )
        _, dst, src, shift = neighbor_matrix_edges(matrix, counts, shifts)
        centers = centers.reshape(-1, 3)
        source = centers[src]
        if cell is not None:
            source = source + image_offsets(shift, cell, dst // atype.shape[1])
        valid = real_atom_edge_mask(atype.reshape(-1), src, dst)
        width = matrix.shape[1]
        if nv_requires_ranking(width, sel):
            keys = nv_rank_distances(source.detach(), centers.detach()[dst], valid)
            ids, _ = rank_candidate_rows(keys, counts, limit, rcut, width=width)
            dst, src, source, valid = dst[ids], src[ids], source[ids], valid[ids]

        # Model-side filtering uses the eager norm of the selected images.
        # Untruncated rows keep the original positions of phantom neighbors.
        distance = torch.linalg.vector_norm(source - centers[dst], dim=-1)
        distance = torch.where(valid, distance, torch.inf)
        return ImageEdges(centers, dst, src, source), distance


def _rank_distances(
    source: torch.Tensor, center: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """Compute Toolkit-Ops selection keys with a fixed Cartesian reduction."""
    delta = (source - center).reshape(*valid.shape, 3)
    rr = torch.linalg.norm(delta, dim=-1)
    return torch.where(valid, rr, float("inf"))


# The compiled reduction can break ties differently from an eager norm.
# Both representations therefore compile the same three-component key.
nv_rank_distances = torch.compile(_rank_distances, dynamic=True)


@torch.no_grad()
def _truncate_to_sel(
    extended_coord: torch.Tensor,
    nlist: torch.Tensor,
    nsel: int,
    rcut: float,
) -> torch.Tensor:
    """Distance-sort the candidate neighbor list and keep the nearest ``nsel``
    within ``rcut``, padding with ``-1`` when fewer neighbors exist.

    The output is the integer ``nlist``; ``extended_coord`` is only read to rank
    candidates and is returned unchanged by the caller. The routine is therefore
    non-differentiable and runs under ``no_grad`` so it never participates in the
    autograd graph (forward, backward, or the second-order pass used to train
    forces), which also avoids retaining the distance temporaries for backward.
    """
    nf, nloc, nnei = nlist.shape
    real_neighbor = nlist >= 0
    safe_nlist = torch.where(real_neighbor, nlist, torch.zeros_like(nlist))
    coord0 = extended_coord[:, :nloc, :]
    index = safe_nlist.view(nf, nloc * nnei, 1).expand(-1, -1, 3)
    coord1 = torch.gather(extended_coord, 1, index).view(nf, nloc, nnei, 3)
    rr = _rank_distances(coord1, coord0[:, :, None, :], real_neighbor)
    rr, order = torch.sort(rr, dim=-1)
    sorted_nlist = torch.gather(safe_nlist, 2, order)
    sorted_nlist = torch.where(rr > rcut, -1, sorted_nlist)
    # ``.contiguous()`` is required: the bare ``[..., :nsel]`` slice keeps the
    # wider candidate stride, but the compiled lower interface freezes the nlist
    # sel axis and asserts a contiguous layout (``assert_size_stride``).
    return sorted_nlist[..., :nsel].contiguous()


# Lower the gather/distance-sort/mask pipeline of `_truncate_to_sel` into a single
# Inductor graph. ``dynamic=True`` keeps the per-system ``(nf, nloc, nnei)`` shapes
# on one compiled graph instead of recompiling per system size, and fusing the
# pipeline avoids materializing the full ``(nf, nloc, nnei, 3)`` distance
# temporaries, which lowers both this step's peak memory and its latency relative
# to eager. Compilation is lazy: it happens on first call, not at import.
_truncate_to_sel_compiled = torch.compile(_truncate_to_sel, dynamic=True)


def _matrix_to_extended_inputs(
    *,
    coord: torch.Tensor,
    atype: torch.Tensor,
    cell: torch.Tensor | None,
    nloc: int,
    neighbor_matrix: torch.Tensor,
    num_neighbors: torch.Tensor,
    shifts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert Toolkit-Ops matrix output to compact extended inputs.

    Toolkit-Ops returns neighbors as a dense matrix over flattened atoms:
    ``neighbor_matrix[dst_global, slot] = src_global`` and
    ``shifts[dst_global, slot] = (sx, sy, sz)``. Here ``dst_global`` and
    ``src_global`` are indices in the concatenated ``nf * nloc`` input.

    DeePMD lower paths use a different contract: ``nlist`` stores indices into
    ``extended_coord``. Local atoms occupy ``[0, nloc)`` in each frame, while
    shifted PBC images must be appended as ghost atoms. This conversion builds
    the minimal ghost set by materializing each unique
    ``(frame, src_local, shift)`` once, then redirects all shifted nlist entries
    to the corresponding compact ghost index.
    """
    nf = coord.shape[0]
    max_neighbors = neighbor_matrix.shape[1]
    device = coord.device
    dtype = coord.dtype
    local_mapping = torch.arange(nloc, dtype=torch.long, device=device)
    local_mapping = local_mapping.unsqueeze(0).expand(nf, -1)
    nlist = torch.full((nf, nloc, max_neighbors), -1, dtype=torch.long, device=device)

    # === Step 1. Flatten valid Toolkit-Ops matrix slots ===
    edge_idx, dst, src, shift = neighbor_matrix_edges(
        neighbor_matrix, num_neighbors, shifts
    )
    if edge_idx.numel() == 0:
        return coord, atype, local_mapping, nlist
    shift = shift.to(torch.long)
    src_local = src % nloc
    frame_idx = dst // nloc
    center_idx = dst % nloc
    slot_idx = edge_idx % max_neighbors
    zero_shift = torch.all(shift == 0, dim=1)

    # Phantom atoms (atype < 0) pad a mixed-nloc batch and have no physical
    # site, but the geometric search still pairs them with real atoms near
    # their placeholder coordinates. Edges touching one are neutralized here,
    # ahead of the ``sum(sel)`` truncation applied by the caller, so that a
    # phantom can never displace a genuine neighbor from a real atom's list.
    # Rather than compacting the edge arrays, which would cost a device sync,
    # such an edge is rewritten to carry the empty marker and routed through
    # the direct branch below: it then writes -1 into its own matrix slot,
    # which is what that slot already holds, and is excluded from the ghost
    # materialization of Step 3.
    real_pair = real_atom_edge_mask(atype.reshape(-1), src, dst)
    src_local = torch.where(real_pair, src_local, -1)
    zero_shift = zero_shift | ~real_pair

    # === Step 2. Direct neighbors keep their local extended indices ===
    # Zero-shift neighbors already live in the leading local block of
    # `extended_coord`, so their DeePMD nlist value is simply `src_local`.
    direct_edge_idx = torch.nonzero(zero_shift, as_tuple=False).flatten()
    nlist[
        frame_idx.index_select(0, direct_edge_idx),
        center_idx.index_select(0, direct_edge_idx),
        slot_idx.index_select(0, direct_edge_idx),
    ] = src_local.index_select(0, direct_edge_idx)

    shifted_edge_idx = torch.nonzero(~zero_shift, as_tuple=False).flatten()
    if shifted_edge_idx.numel() == 0:
        return coord, atype, local_mapping, nlist
    if cell is None:
        raise RuntimeError("Non-periodic Toolkit-Ops neighbor list returned shifts.")

    # === Step 3. Materialize each unique shifted atom once per frame ===
    # A shifted source may appear in many center atoms' neighbor slots.  Dedup by
    # `(frame, src_local, shift)` so all such slots share one compact ghost atom.
    ghost_keys = torch.cat(
        [
            frame_idx.index_select(0, shifted_edge_idx).unsqueeze(1),
            src_local.index_select(0, shifted_edge_idx).unsqueeze(1),
            shift.index_select(0, shifted_edge_idx),
        ],
        dim=1,
    )
    unique_keys, inverse = torch.unique(ghost_keys, dim=0, return_inverse=True)
    ghost_frame = unique_keys[:, 0].to(dtype=torch.long)
    ghost_src = unique_keys[:, 1].to(dtype=torch.long)
    ghost_shift = unique_keys[:, 2:]

    # Assign per-frame compact ghost indices.  `ghost_rank` is the offset within
    # a frame's ghost block, so the final extended index is `nloc + ghost_rank`.
    # The `.item()` sync is only used to size the padded dense output.
    ghost_count = torch.bincount(ghost_frame, minlength=nf)
    max_extra = int(ghost_count.max().item())
    order = torch.argsort(ghost_frame)
    sorted_frame = ghost_frame.index_select(0, order)
    frame_start = torch.cumsum(ghost_count, dim=0) - ghost_count
    sorted_rank = torch.arange(
        unique_keys.shape[0], dtype=torch.long, device=device
    ) - frame_start.index_select(0, sorted_frame)
    ghost_rank = torch.empty_like(sorted_rank)
    ghost_rank[order] = sorted_rank
    ghost_index = nloc + ghost_rank

    extended_coord = torch.zeros((nf, nloc + max_extra, 3), dtype=dtype, device=device)
    extended_atype = torch.full(
        (nf, nloc + max_extra), -1, dtype=atype.dtype, device=device
    )
    mapping = torch.zeros((nf, nloc + max_extra), dtype=torch.long, device=device)
    extended_coord[:, :nloc] = coord
    extended_atype[:, :nloc] = atype
    mapping[:, :nloc] = local_mapping

    # Convert integer cell shifts to Cartesian ghost coordinates and record the
    # extended-to-local mapping used later to scatter forces/virials back.
    shift_cart = image_offsets(ghost_shift, cell, ghost_frame)
    extended_coord[ghost_frame, ghost_index] = (
        coord[ghost_frame, ghost_src] + shift_cart
    )
    extended_atype[ghost_frame, ghost_index] = atype[ghost_frame, ghost_src]
    mapping[ghost_frame, ghost_index] = ghost_src

    # Redirect shifted neighbor slots to their compact ghost indices.  `inverse`
    # maps each shifted edge's key back to its row in `unique_keys`.
    shifted_nlist_values = ghost_index.index_select(0, inverse)
    shifted_frames = frame_idx.index_select(0, shifted_edge_idx)
    shifted_centers = center_idx.index_select(0, shifted_edge_idx)
    shifted_slots = slot_idx.index_select(0, shifted_edge_idx)
    nlist[shifted_frames, shifted_centers, shifted_slots] = shifted_nlist_values
    return extended_coord, extended_atype, mapping, nlist
