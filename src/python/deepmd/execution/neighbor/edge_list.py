# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical edge lists and frame assembly for device neighbor searches."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    NamedTuple,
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
    candidate_radius,
    rank_candidate_rows,
)
from deepmd.dpmodel.neighbor.region import (
    image_translations,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.dpmodel.neighbor.exclusions import (
        PairExclusions,
    )
    from deepmd.dpmodel.neighbor.graph import (
        GraphLayout,
        NeighborGraph,
    )


def order_full_neighbors(graph: NeighborGraph, nodes: int) -> NeighborGraph:
    """Fix the reduction order of a full graph before constructing its CSR views.

    Parallel searches can emit a center's neighbors in any order. Repeated
    periodic images share their endpoints, so the relative position completes
    the key. Guard rows stay outside the active prefix. Ranked slots retain
    the producer's order and never pass through this operation.
    """
    if not torch.are_deterministic_algorithms_enabled():
        return graph
    src, dst = graph.edge_index
    x, y, z = graph.edge_vec.detach().unbind(1)
    order = torch.argsort(z, stable=True)
    for key in (y, x, src, torch.where(graph.edge_mask, dst, nodes)):
        order = order[torch.argsort(key[order], stable=True)]
    graph.edge_index = graph.edge_index.index_select(1, order)
    graph.edge_vec = graph.edge_vec.index_select(0, order)
    graph.edge_mask = graph.edge_mask.index_select(0, order)
    return graph


def image_search_radius(
    rcut: float, dtype: torch.dtype, box: torch.Tensor | None
) -> float:
    """Cover rounding at the scale of the wrapped Cartesian endpoints.

    Strict providers take a host scalar. A periodic device batch transfers
    only the maximum cell extent used for the candidate tolerance.
    """
    extent = 0.0
    if box is not None and box.numel():
        extent = float(box.detach().reshape(-1, 3, 3).abs().sum(1).amax())
    eps = torch.finfo(dtype).eps
    if box is not None:
        eps = max(eps, torch.finfo(box.dtype).eps)
    return candidate_radius(rcut, eps=eps, extent=extent)


def _unique_images(
    src: torch.Tensor, shifts: torch.Tensor, nodes: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group selected ghosts by flat source and integer lattice shift."""
    if src.device.type == "cpu":
        # A scalar key avoids per-row comparisons on the CPU. The width
        # bounds every shifted digit and the source occupies the high part.
        lo, hi = torch.aminmax(shifts)
        width = int(hi) - int(lo) + 1
        if nodes * width**3 < 1 << 63:
            x, y, z = (shifts.to(torch.int64) - lo).unbind(1)
            packed = ((src * width + x) * width + y) * width + z
            keys, inverse = torch.unique(packed, sorted=True, return_inverse=True)
            image = torch.stack(
                ((keys // width**2) % width, (keys // width) % width, keys % width),
                dim=1,
            )
            return keys // width**3, image + lo, inverse

    keys, inverse = torch.unique(
        torch.cat((src[:, None], shifts), dim=1),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    return keys[:, 0], keys[:, 1:], inverse


def image_positions(
    coord: torch.Tensor,
    cell: torch.Tensor | None,
    src: torch.Tensor,
    shifts: torch.Tensor | None,
) -> torch.Tensor:
    """Form each differentiable source image before subtracting its center."""
    source = coord.reshape(-1, 3).index_select(0, src)
    if cell is None or shifts is None:
        return source
    # A symbolic batch must also accept a single frame at replay.
    if not isinstance(cell.shape[0], int) or cell.shape[0] != 1:
        cell = cell.index_select(0, src // coord.shape[1])
    return source + image_translations(shifts, cell)


class ImageCandidates(NamedTuple):
    """Periodic neighbor candidates on a rectangular frame-major atom axis."""

    coord: torch.Tensor
    cell: torch.Tensor | None
    dst: torch.Tensor
    src: torch.Tensor
    shifts: torch.Tensor | None
    counts: torch.Tensor
    destination_sorted: bool
    width: int | None = None

    @torch.no_grad()
    def _rank(
        self, images: torch.Tensor, rcut: float, limit: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return candidate IDs and slots after ranking by distance, shift and owner."""
        centers = self.coord.reshape(-1, 3).index_select(0, self.dst)
        distance = torch.linalg.vector_norm(images - centers, dim=-1)
        owners, shifts = self.src, self.shifts
        group = None
        if not self.destination_sorted:
            group = torch.argsort(self.dst, stable=True)
            distance = distance[group]
            owners = owners[group]
            if shifts is not None:
                shifts = shifts[group]
        ids, slots = rank_candidate_rows(
            distance,
            self.counts,
            limit,
            rcut,
            width=self.width,
            owners=owners,
            shifts=shifts,
        )
        return (ids if group is None else group[ids]), slots

    def ranked_edges(self, rcut: float, limit: int) -> ImageEdges:
        """Keep selected image coordinates differentiable on the original node axis."""
        images = image_positions(self.coord, self.cell, self.src, self.shifts)
        ids, _ = self._rank(images, rcut, limit)
        return ImageEdges(
            self.coord.reshape(-1, 3),
            self.dst.index_select(0, ids),
            self.src.index_select(0, ids),
            images.index_select(0, ids),
        )

    def extended(
        self, atype: torch.Tensor, rcut: float, limit: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Materialize each selected periodic image once on its host frame."""
        coord = self.coord
        nf, nloc = coord.shape[:2]
        device = coord.device
        mapping = torch.arange(nloc, dtype=torch.int64, device=device).expand(nf, -1)
        rows = torch.full((nf, nloc, limit), -1, dtype=torch.int64, device=device)
        if not self.dst.numel():
            return coord, atype, rows, mapping

        with torch.no_grad():
            images = image_positions(self.coord, self.cell, self.src, self.shifts)
            ids, slots = self._rank(images, rcut, limit)
        dst = self.dst.index_select(0, ids)
        src = self.src.index_select(0, ids)
        columns = src % nloc
        if self.shifts is not None:
            shifts = self.shifts.index_select(0, ids)
            (shifted,) = torch.where(torch.any(shifts != 0, dim=1))
            if shifted.numel():
                image_src, image_shifts, inverse = _unique_images(
                    src[shifted], shifts[shifted], nf * nloc
                )
                images = image_positions(self.coord, self.cell, image_src, image_shifts)
                coord, atype, mapping, ghosts = self._extend(
                    atype, mapping, image_src, images
                )
                columns[shifted] = ghosts[inverse]
        rows.view(-1, limit)[dst, slots] = columns
        return coord, atype, rows, mapping

    def _extend(
        self,
        atype: torch.Tensor,
        mapping: torch.Tensor,
        src: torch.Tensor,
        images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Append unique images in source order, padding to a common width."""
        nf, nloc = atype.shape
        rank = torch.arange(len(src), dtype=torch.int64, device=atype.device)
        if nf == 1:
            positions = images[None]
            species = atype[:, src]
            owners = src[None]
        else:
            # Sorting by flat source first makes each frame's ghosts contiguous.
            frame, owner = src // nloc, src % nloc
            counts = torch.bincount(frame, minlength=nf)
            rank -= (counts.cumsum(0) - counts)[frame]
            width = int(counts.max())
            positions = self.coord.new_zeros((nf, width, 3))
            species = atype.new_full((nf, width), -1)
            owners = mapping.new_zeros((nf, width))
            positions[frame, rank] = images
            species[frame, rank] = atype[frame, owner]
            owners[frame, rank] = owner
        return (
            torch.cat((self.coord, positions), dim=1),
            torch.cat((atype, species), dim=1),
            torch.cat((mapping, owners), dim=1),
            nloc + rank,
        )


def search_frames(
    coord: torch.Tensor,
    box: torch.Tensor | None,
    node_mask: torch.Tensor | None,
    search: Callable[
        [int, torch.Tensor, torch.Tensor | None],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ],
) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Search only physical atoms and restore each endpoint to its original frame slot."""
    nf, width = coord.shape[:2]
    for frame in range(nf if width else 0):
        points = coord[frame]
        nodes = None
        if node_mask is not None:
            (occupied,) = torch.where(node_mask[frame])
            if not occupied.numel():
                continue
            if occupied.numel() != width:
                nodes = occupied
                points = points.index_select(0, nodes)
        center, source, geometry = search(
            frame, points, box[frame] if box is not None else None
        )
        if nodes is not None:
            center = nodes.index_select(0, center)
            source = nodes.index_select(0, source)
        yield frame, center, source, geometry


def frame_pairs(
    coord: torch.Tensor,
    box: torch.Tensor | None,
    node_mask: torch.Tensor | None,
    compute: Callable[
        [int, torch.Tensor, torch.Tensor | None],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ],
    *,
    return_vectors: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lift per-frame image shifts or displacements onto the flat node axis."""
    parts = []
    for frame, dst, src, values in search_frames(coord, box, node_mask, compute):
        if frame:
            offset = frame * coord.shape[1]
            dst, src = dst + offset, src + offset
        parts.append((dst, src, values))
    if not parts:
        empty = coord.new_empty(0, dtype=torch.int64)
        geometry = coord.new_empty((0, 3)) if return_vectors else empty.reshape(0, 3)
        return empty, empty, geometry
    if len(parts) == 1:
        return parts[0]
    dst, src, values = zip(*parts, strict=True)
    return torch.cat(dst), torch.cat(src), torch.cat(values)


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
    pair_excl: PairExclusions | None,
    compact: bool,
    with_csr: bool,
    canonicalize: bool,
) -> NeighborGraph:
    """Combine single-frame searches in frame order on the coordinate device.

    Detached indices refer to the original slots so coordinate and lattice
    derivatives remain on their physical inputs.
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
    parts = [
        (center, source, image, torch.full_like(center, frame))
        for frame, center, source, image in search_frames(
            coord, box, types >= 0, search
        )
    ]
    if not parts:
        center = source = frame_id = torch.empty(0, dtype=torch.int64, device=device)
        image = center.reshape(0, 3)
    elif len(parts) == 1:
        center, source, image, frame_id = parts[0]
    else:
        center, source, image, frame_id = (
            torch.cat(fields) for fields in zip(*parts, strict=True)
        )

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
