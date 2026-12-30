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
    finalize_neighbor_graph,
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


def neighbor_matrix_edges(
    neighbor_matrix: torch.Tensor,
    num_neighbors: torch.Tensor,
    shifts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather flat slots, centers, sources and image shifts in matrix row order.

    The first num_neighbors[i] columns in row i are valid. Both endpoints
    index the flattened search batch. Only the extended-atom representation
    needs the original slot numbers to redirect periodic neighbors.
    """
    width = neighbor_matrix.shape[1]
    cols = torch.arange(width, dtype=torch.long, device=neighbor_matrix.device)
    valid = cols < num_neighbors.unsqueeze(1)
    slots = torch.nonzero(valid.reshape(-1), as_tuple=False).flatten()
    dst = slots // width
    src = neighbor_matrix.reshape(-1).index_select(0, slots).to(torch.long)
    shift = shifts.reshape(-1, 3).index_select(0, slots)
    return slots, dst, src, shift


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
