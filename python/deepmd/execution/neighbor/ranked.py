# SPDX-License-Identifier: LGPL-3.0-or-later
"""Distance-ranked neighbor graphs for local PyTorch models."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    apply_pair_exclusion,
    build_bounded_graph,
    build_external_graph,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
    ranked_image_graph,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    ordered_edge_view,
    rank_candidate_rows,
)
from deepmd.execution.neighbor.auto_neighbor_list import (
    AdaptiveNeighborList,
)
from deepmd.execution.neighbor.edge_list import (
    image_offsets,
    neighbor_matrix_edges,
    real_atom_edge_mask,
)
from deepmd.execution.neighbor.nv_nlist import (
    NvNeighborList,
    nv_rank_distances,
    nv_requires_ranking,
    nv_search_matrix,
)
from deepmd.execution.neighbor.vesin_neighbor_list import (
    VesinNeighborList,
    select_vesin_rows,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )
    from deepmd.dpmodel.neighbor.neighbor_list import (
        NeighborList,
    )


def _vesin_edges(
    search: VesinNeighborList,
    coords: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    limit: int,
) -> ImageEdges:
    """Select real images using each frame's candidate width for distance ties."""
    nf, nloc = atype.shape
    if box is not None:
        box = box.to(coords).reshape(nf, 3, 3)
    frames = []
    for frame in range(nf):
        pos = coords[frame]
        cell = None if box is None else box[frame]
        dst, src, shifted, images = search.candidates(
            pos, cell, atype[frame], rcut, frame
        )
        source = pos[src]
        source[shifted] = images
        ids, _ = select_vesin_rows(pos, dst, source, rcut, limit)
        offset = frame * nloc
        frames.append((dst[ids] + offset, src[ids] + offset, source[ids]))
    dst, src, source = (
        parts[0] if nf == 1 else torch.cat(parts) for parts in zip(*frames, strict=True)
    )
    return ImageEdges(coords.reshape(-1, 3), dst, src, source)


def _nv_edges(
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


def build_ranked_graph(
    coords: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    sel: list[int],
    *,
    pair_excl: PairExcludeMask | None,
    edge_dtype: torch.dtype | None,
    coord_dtype: torch.dtype,
    sort_neighbors: bool,
    mixed_types: bool = True,
    neighbor_list: NeighborList | ImageEdges | None = None,
) -> NeighborGraph:
    """Select the bounded neighborhood and bind its differentiable geometry.

    ASE supplies preselected images. Device searches receive tensors in
    input precision. The mixed limit precedes model exclusions. Inference
    providers with separate species budgets assign them before the model's
    own cutoff check. Direct strategies supply mixed candidates.
    """
    nf, nloc = atype.shape
    limit = sum(sel)
    coords = coords.reshape(nf, nloc, 3)
    # A user strategy may override a built-in search. Its supplied rows,
    # including exclusions and explicit holes, define the candidate order.
    if type(neighbor_list) is AdaptiveNeighborList:
        neighbor_list = neighbor_list.resolve(coords, atype)
    if neighbor_list is None or type(neighbor_list) is DefaultNeighborList:
        graph = build_bounded_graph(
            coords,
            atype,
            box,
            rcut,
            limit,
            method="dense" if neighbor_list is None else "auto",
            edge_dtype=edge_dtype,
            coord_dtype=coord_dtype,
            preserve_holes=not sort_neighbors,
        )
        filtered = apply_pair_exclusion(graph, atype.reshape(-1), pair_excl)
        if sort_neighbors and filtered is not graph:
            filtered = ordered_edge_view(filtered, torch.where(filtered.edge_mask)[0])
        return filtered
    if type(neighbor_list) is NvNeighborList:
        edges, distance = _nv_edges(coords, atype, box, rcut, sel)
    elif type(neighbor_list) is VesinNeighborList:
        edges = _vesin_edges(neighbor_list, coords, atype, box, rcut, limit)
        distance = None
    else:
        return build_external_graph(
            coords,
            atype,
            box,
            rcut,
            sel,
            neighbor_list=neighbor_list,
            pair_excl=pair_excl,
            edge_dtype=edge_dtype,
            coord_dtype=coord_dtype,
            sort_neighbors=sort_neighbors,
            mixed_types=mixed_types,
        )
    return ranked_image_graph(
        edges,
        atype,
        rcut,
        sel,
        pair_excl=pair_excl,
        edge_dtype=edge_dtype,
        coord_dtype=coord_dtype,
        sort_neighbors=sort_neighbors,
        distance=distance,
        mixed_types=mixed_types,
    )
