# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical edge lists and frame assembly for device neighbor searches."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.neighbor.graph import (
    neighbor_graph_from_ijs,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
    finalize_neighbor_graph,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    rank_candidate_rows,
    requires_candidate_ranking,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )
    from deepmd.dpmodel.neighbor.graph import (
        GraphLayout,
        NeighborGraph,
    )


def real_atom_edge_mask(
    atype_flat: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
) -> torch.Tensor:
    """Keep only the edges whose two endpoints are both real atoms.

    Phantom atoms (``atype < 0``) pad a mixed-nloc batch to a rectangular
    shape: they occupy a tensor slot but no physical site. A geometric
    neighbor search cannot know that, and reports them as neighbors of
    whichever real atoms lie near their placeholder coordinates. Dropping
    those edges restores the invariant that a phantom neither carries an
    environment of its own nor enters a real atom's.

    Parameters
    ----------
    atype_flat : torch.Tensor
        Atom types flattened over the batch, with shape ``(nf * nloc,)``.
    src : torch.Tensor
        Source endpoint of each edge, indexing ``atype_flat``.
    dst : torch.Tensor
        Destination endpoint of each edge, indexing ``atype_flat``.

    Returns
    -------
    torch.Tensor
        Boolean mask over edges, with shape ``(nedge,)``.
    """
    return (atype_flat[src] >= 0) & (atype_flat[dst] >= 0)


def image_offsets(
    shifts: torch.Tensor, cell: torch.Tensor, frame: torch.Tensor | None = None
) -> torch.Tensor:
    """Convert integer lattice shifts to displacements in the search precision.

    A single cell with shape (3, 3) uses a short reduction, avoiding a tall
    matrix product for three-component vectors. Batched cells use the frame
    of each image and retain the batched contraction used for ranking.
    """
    shifts = shifts.to(dtype=cell.dtype)
    if frame is None:
        return (shifts[:, :, None] * cell).sum(1)
    return torch.bmm(shifts.unsqueeze(1), cell.index_select(0, frame)).squeeze(1)


@torch.no_grad()
def _image_distances(edges: ImageEdges) -> torch.Tensor:
    return torch.linalg.vector_norm(
        edges.images - edges.centers.index_select(0, edges.dst), dim=-1
    )


def rank_image_rows(
    edges: ImageEdges,
    shifts: torch.Tensor | None,
    counts: torch.Tensor,
    rcut: float,
    limit: int,
    *,
    destination_sorted: bool,
    width: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return original candidate indices and their slots after distance ranking."""
    distance = _image_distances(edges)
    owners = edges.src
    group = None
    if not destination_sorted:
        group = torch.argsort(edges.dst, stable=True)
        distance = distance[group]
        owners = owners[group]
        if shifts is not None:
            shifts = shifts[group]
    ids, slots = rank_candidate_rows(
        distance, counts, limit, rcut, width=width, owners=owners, shifts=shifts
    )
    return (ids if group is None else group[ids]), slots


def select_image_edges(
    edges: ImageEdges,
    shifts: torch.Tensor | None,
    counts: torch.Tensor,
    rcut: float,
    sel: list[int],
    *,
    destination_sorted: bool,
    mixed_types: bool,
    require_order: bool,
    width: int | None = None,
) -> ImageEdges:
    """Select bounded images, preserving the derivative of each chosen position.

    A matrix search supplies its width. For a variable-length search the
    largest count is read once for both quota selection and row ranking.
    """
    if not edges.dst.numel():
        return edges
    if width is None:
        width = int(counts.max())
    if requires_candidate_ranking(
        width, sel, mixed_types=mixed_types, require_order=require_order
    ):
        ids, _ = rank_image_rows(
            edges,
            shifts,
            counts,
            rcut,
            sum(sel),
            destination_sorted=destination_sorted,
            width=width,
        )
    else:
        # A nonbinding quota needs only the cutoff and stable center grouping.
        keep = _image_distances(edges) <= rcut
        if bool(keep.all()):
            if destination_sorted:
                return edges
            ids = torch.argsort(edges.dst, stable=True)
        else:
            ids = torch.nonzero(keep).flatten()
            if not destination_sorted:
                ids = ids[torch.argsort(edges.dst[ids], stable=True)]
    return ImageEdges(
        edges.centers,
        edges.dst.index_select(0, ids),
        edges.src.index_select(0, ids),
        edges.images.index_select(0, ids),
    )


def build_neighbor_graph_from_frames(
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    layout: GraphLayout | None,
    search: Callable[
        [int, torch.Tensor, torch.Tensor | None],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ],
    *,
    destination_sorted: bool,
    pair_excl: PairExcludeMask | None,
    compact: bool,
    with_csr: bool,
    canonicalize: bool,
) -> NeighborGraph:
    """Combine single-frame searches in frame order on the coordinate device.

    The search supplies detached local indices and image shifts. A single
    stable selection removes pairs incident on virtual atoms across all frames
    before the differentiable geometry and edge capacity are evaluated.
    """
    if coord.ndim != 3:
        # A flattened Cartesian axis still contains one row per frame.
        shape = atype.shape if atype.ndim == 2 else (1, -1)
        coord = coord.reshape(*shape, 3)
    nf, nloc, _ = coord.shape
    if box is not None:
        box = box.reshape(nf, 3, 3)
    device = coord.device
    types = torch.as_tensor(atype, device=device).reshape(nf, nloc)
    parts = []
    for frame in range(nf if nloc else 0):
        center, source, image = search(
            frame, coord[frame], box[frame] if box is not None else None
        )
        parts.append((center, source, image, torch.full_like(center, frame)))

    if not parts:
        center = source = frame_id = torch.empty(0, dtype=torch.int64, device=device)
        image = center.reshape(0, 3)
    else:
        if nf == 1:
            center, source, image, frame_id = parts[0]
        else:
            center, source, image, frame_id = (
                torch.cat(fields) for fields in zip(*parts, strict=True)
            )
        keep = (types[frame_id, center] >= 0) & (types[frame_id, source] >= 0)
        indices = torch.nonzero(keep, as_tuple=False).flatten()
        center = center.index_select(0, indices)
        source = source.index_select(0, indices)
        image = image.index_select(0, indices)
        frame_id = frame_id.index_select(0, indices)

    graph = neighbor_graph_from_ijs(
        center,
        source,
        image,
        coord,
        box,
        frame_id,
        torch.full((nf,), nloc, dtype=torch.int64, device=device),
        layout=layout,
    )
    return finalize_neighbor_graph(
        graph,
        nf * nloc,
        atype=types,
        pair_excl=pair_excl,
        compact=compact,
        with_csr=with_csr,
        canonicalize=canonicalize,
        destination_sorted=destination_sorted,
    )
