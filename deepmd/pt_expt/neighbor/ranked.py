# SPDX-License-Identifier: LGPL-3.0-or-later
"""Distance-ranked neighbor graphs for local PyTorch models."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np
import torch

from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    NeighborSelection,
    apply_pair_exclusion,
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    edge_displacements,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    nearest_neighbors,
    ordered_edge_view,
    rank_candidate_rows,
    type_slots,
)
from deepmd.dpmodel.neighbor.nlist import (
    format_nlist,
)
from deepmd.infer.nlist_builder import (
    ase_candidates,
)
from deepmd.pt_expt.neighbor.auto_neighbor_list import (
    AdaptiveNeighborList,
)
from deepmd.pt_expt.neighbor.edge_list import (
    image_offsets,
    neighbor_matrix_edges,
    real_atom_edge_mask,
)
from deepmd.pt_expt.neighbor.nv_nlist import (
    NvNeighborList,
    nv_rank_distances,
    nv_requires_ranking,
    nv_search_matrix,
)
from deepmd.pt_expt.neighbor.vesin_neighbor_list import (
    VesinNeighborList,
    select_vesin_rows,
)

if TYPE_CHECKING:
    from ase.neighborlist import (
        NewPrimitiveNeighborList,
    )

    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )
    from deepmd.dpmodel.neighbor.neighbor_list import (
        NeighborList,
    )


class ImageEdges(NamedTuple):
    """Physical image pairs with flat center and owner indices.

    Centers index the node axis with shape (N, 3). Each source retains its
    image coordinate even when several images have the same owner.
    """

    centers: torch.Tensor
    dst: torch.Tensor
    src: torch.Tensor
    images: torch.Tensor
    shifted: torch.Tensor | None = None
    """Periodic flags when the caller expands physical atoms into sites."""


def ase_image_edges(
    neighbor_list: NewPrimitiveNeighborList,
    coords: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None,
    radius: float,
    *,
    device: torch.device,
    limit: int | None = None,
) -> ImageEdges:
    """Collect ASE image edges on the model device.

    Without a limit, every real candidate inside the radius retains its ASE
    row order for subsequent site expansion. A bounded search selects the
    nearest images in NumPy before transferring them to the model device.

    Returns
    -------
    ImageEdges
        Physical coordinates with shape (N, 3), flat center and owner IDs,
        and source image coordinates with shape (E, 3). The same owner can
        occur in multiple images. Unbounded candidates also carry a flag
        for each edge identifying images outside the local cell.
    """
    nf, nloc = atype.shape
    coords = coords.reshape(nf, nloc, 3)
    frames = []
    shifts = []
    for frame in range(nf):
        cell = None if box is None else box[frame].reshape(3, 3)
        dst, src, images, shifted, distance = ase_candidates(
            neighbor_list, coords[frame], atype[frame], cell, radius
        )
        if limit is None:
            ids = np.flatnonzero(distance <= radius)
            shifts.append(shifted[ids])
        else:
            ids, _ = rank_candidate_rows(
                distance, np.bincount(dst, minlength=nloc), limit, radius
            )
        offset = frame * nloc
        frames.append((dst[ids] + offset, src[ids] + offset, images[ids]))

    def upload(parts: tuple[np.ndarray, ...]) -> torch.Tensor:
        data = parts[0] if nf == 1 else np.concatenate(parts)
        return torch.as_tensor(data, device=device)

    dst, src, images = (upload(parts) for parts in zip(*frames, strict=True))
    centers = torch.as_tensor(coords, dtype=torch.float64, device=device)
    return ImageEdges(
        centers.reshape(-1, 3),
        dst,
        src,
        images.to(centers.dtype),
        upload(tuple(shifts)) if shifts else None,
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


def _external_edges(
    strategy: NeighborList,
    coords: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    sel: list[int],
    pair_excl: PairExcludeMask | None,
    sort_neighbors: bool,
) -> tuple[ImageEdges, torch.Tensor, bool]:
    """Select mixed rows supplied by an external neighbor strategy.

    The provider owns model-level exclusions. A short, already ordered row
    retains its interior holes, whereas an oversized candidate row always
    requires a distance sort. Periodic images map to local owners only after
    gathering their positions.
    """
    nf, nloc = atype.shape
    positions, _, rows, owners = strategy.build(
        coords, atype, box, rcut, sel, pair_excl=pair_excl
    )
    positions = positions.reshape(nf, owners.shape[1], 3)
    centers = positions[:, :nloc].reshape(-1, 3)
    # Apply the dense lower's cutoff and mixed cap before species quotas.
    # A compact graph does not need the trailing padding of short rows.
    limit = sum(sel)
    sort_neighbors = sort_neighbors or rows.shape[-1] > limit
    width = min(rows.shape[-1], limit)
    rows = format_nlist(positions, rows, width, rcut, extra_nlist_sort=sort_neighbors)
    rows = rows.reshape(nf * nloc, width)
    valid = rows >= 0
    if not sort_neighbors and width:
        columns = torch.arange(width, dtype=torch.int64, device=rows.device)
        stop = torch.where(valid, columns + 1, 0).amax(1)
        valid = columns < stop[:, None]
    dst, slot = torch.where(valid)
    frame = dst // nloc
    image = rows[dst, slot]
    lookup = image.clamp_min(0)
    source = positions[frame, lookup]
    src = owners[frame, lookup].long() + frame * nloc
    return ImageEdges(centers, dst, src, source), image >= 0, sort_neighbors


def _image_graph(
    edges: ImageEdges,
    atype: torch.Tensor,
    limit: int,
    edge_dtype: torch.dtype | None,
    coord_dtype: torch.dtype,
    sort_neighbors: bool,
) -> NeighborGraph:
    """Bind selected images at the precisions of the model and its inputs."""
    nf, nloc = atype.shape
    centers, dst, src, source, _ = edges
    sources = source.to(coord_dtype) if edge_dtype is None else None
    vectors, physical = edge_displacements(
        source, centers[dst], edge_dtype or coord_dtype, coord_dtype
    )
    return NeighborGraph(
        n_node=atype.new_full((nf,), nloc),
        edge_index=torch.stack((src, dst)),
        edge_vec=vectors,
        edge_mask=torch.ones_like(src, dtype=torch.bool),
        destination_sorted=True,
        selection=NeighborSelection(
            limit,
            centers.to(coord_dtype),
            physical,
            preserve_holes=not sort_neighbors,
            sources=sources,
        ),
    )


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
    distance = None
    occupied = None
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
    else:
        if type(neighbor_list) is NvNeighborList:
            edges, distance = _nv_edges(coords, atype, box, rcut, sel)
        elif type(neighbor_list) is VesinNeighborList:
            edges = _vesin_edges(neighbor_list, coords, atype, box, rcut, limit)
        elif isinstance(neighbor_list, ImageEdges):
            edges = neighbor_list
            # The torch norm can change ties and cutoff membership after
            # NumPy has selected a bounded row.
            distance = torch.linalg.vector_norm(
                edges.images - edges.centers[edges.dst], dim=-1
            )
        else:
            edges, occupied, sort_neighbors = _external_edges(
                neighbor_list, coords, atype, box, rcut, sel, pair_excl, sort_neighbors
            )
            pair_excl = None
        graph = _image_graph(
            edges, atype, limit, edge_dtype, coord_dtype, sort_neighbors
        )

    # ASE and NV have already selected the images. Assign their species
    # slots before rechecking the cutoff in the model's precision.
    if distance is not None and not mixed_types:
        occupied = torch.isfinite(distance)
    if occupied is not None:
        graph.edge_mask = occupied
        if not mixed_types:
            selected = torch.zeros_like(graph.edge_mask)
            for slots in type_slots(graph, atype.reshape(-1), sel):
                selected[slots.edges] = True
            graph.edge_mask = selected
    if distance is not None:
        graph.edge_mask &= distance <= rcut
    filtered = apply_pair_exclusion(graph, atype.reshape(-1), pair_excl)
    if sort_neighbors and (distance is not None or filtered is not graph):
        # Forced sorting packs surviving ranks even for descriptors which
        # explicitly read the positions of omitted neighbors.
        (keep,) = torch.where(filtered.edge_mask)
        if distance is not None:
            order = nearest_neighbors(
                filtered.edge_index[1, keep], distance[keep], atype.numel(), limit
            )
            keep = keep[order]
        filtered = ordered_edge_view(filtered, keep)
    return filtered
