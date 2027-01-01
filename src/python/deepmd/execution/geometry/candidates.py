# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device searches and external candidates with differentiable displacements."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    replace,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import array_api_compat
import torch

from deepmd.atomistic.cell import (
    cell_indices,
    image_translations,
    normalize_coord,
    validate_cells,
)
from deepmd.atomistic.neighbors import (
    NeighborList,
    SelectedSlots,
    SelectedTypeSlots,
    stable_id_rows,
    validate_selected_rows,
)
from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.neighbor.local.graph import (
    GraphLayout,
    ImageEdges,
    NeighborGraph,
    apply_pair_exclusion,
    pad_and_guard_edges,
)
from deepmd.dpmodel.neighbor.local.images import (
    image_bounds,
)
from deepmd.dpmodel.neighbor.local.selection import (
    finalize_neighbor_graph,
    format_nlist,
    nearest_neighbors,
    rank_candidate_rows,
    ranked_image_graph,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
    order_full_neighbors,
)
from deepmd.execution.search.dense import (
    _mapped_images,
    candidate_radius,
    extend_coordinates,
    image_candidates,
    image_shifts,
)
from deepmd.tensors.array_api import (
    xp_asarray_nodetach,
    xp_check_all,
    xp_take_rows,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from ase.neighborlist import (
        NewPrimitiveNeighborList,
    )

    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel.composition.terms.site import (
        BaseAtomicModel,
    )
    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.dpmodel.neighbor.local.neighborhood import (
        GraphSearch,
    )
    from deepmd.dpmodel.neighbor.local.ownership import (
        FrameExchange,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )
    from deepmd.execution.search.vesin import (
        VesinNeighborSearch,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


def neighbor_graph_from_ijs(
    i: Array,
    j: Array,
    S: Array,
    coord: Array,
    box: Array | None,
    nframe_id: Array,
    n_node: Array,
    layout: GraphLayout | None = None,
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
    destination_sorted: bool = False,
) -> NeighborGraph:
    """Convert a sparse ``(i, j, S)`` edge list into a :class:`NeighborGraph`.

    Search providers must supply aligned columns with valid frame indices
    and frame-local endpoints. Recompute displacements from coordinates and
    cells to preserve derivatives.

    Parameters
    ----------
    i
        (E,) int per-edge center, index within its own frame.
    j
        (E,) int per-edge neighbor, index within its own frame.
    S
        (E, 3) int periodic-image shift: the neighbor sits at ``coord[j] + S @ box``.
    coord
        (N, 3) local coordinates, frame-major over ``n_node``.
    box
        (nf, 3, 3) simulation cell, or ``None`` for non-periodic (``S`` ignored).
    nframe_id
        (E,) int frame index of each edge.
    n_node
        (nf,) int atoms per frame. Frames occupy contiguous blocks of the node
        axis in order, so the prefix sums of this vector are the frame offsets
        that turn a within-frame index into a node index. A batch padded to a
        common width is the special case where every entry is that width.
    layout
        Edge capacity and number of guards for a dynamic edge axis.
    with_csr
        Whether to construct destination/source CSR views for a consumer that
        requires edge-grouped reductions.
    canonicalize
        Whether to reorder every edge field into destination-major form. Implies
        ``with_csr=True``.
    destination_sorted
        Whether the flattened destination index ``i + frame_offset`` already
        ascends across the complete edge list, so that destination grouping
        holds without a sort. Sorting ``i`` independently inside each frame is
        sufficient only when the frame edge blocks themselves are ordered.

    Returns
    -------
    NeighborGraph
        ``edge_index`` holds node indices (src=neighbor, dst=center) and
        ``edge_vec = coord[j] + S@box - coord[i]``.
    """
    if layout is None:
        layout = GraphLayout()
    xp = array_api_compat.array_namespace(coord)
    dev = array_api_compat.device(coord)
    n_node = xp.asarray(n_node, device=dev, dtype=xp.int64)
    nf = n_node.shape[0]
    coord_flat = xp.reshape(coord, (-1, 3))
    i = xp.asarray(i, device=dev, dtype=xp.int64)
    j = xp.asarray(j, device=dev, dtype=xp.int64)
    nframe_id = xp.asarray(nframe_id, device=dev, dtype=xp.int64)
    # Within-frame indices become node indices through the frame offsets.
    if nf == 1:
        i_flat, j_flat = i, j
    else:
        offset = xp.take(xp.cumulative_sum(n_node) - n_node, nframe_id, axis=0)
        i_flat = i + offset
        j_flat = j + offset
    r_i = xp.take(coord_flat, i_flat, axis=0)
    r_j = xp.take(coord_flat, j_flat, axis=0)
    edge_vec = r_j - r_i
    if box is not None:
        box = xp_asarray_nodetach(xp, box, device=dev)
        box = xp.reshape(box, (nf, 3, 3))
        box_per_edge = box if nf == 1 else xp.take(box, nframe_id, axis=0)
        S = xp.asarray(S, device=dev, dtype=box.dtype)
        # shift[e, b] = sum_a S[e, a] * box[e, a, b]
        shift = xp.sum(S[:, :, None] * box_per_edge, axis=1)  # (E, 3)
        edge_vec = edge_vec + shift
    edge_index = xp.stack([j_flat, i_flat], axis=0)
    edge_index, edge_vec, edge_mask = pad_and_guard_edges(
        edge_index,
        edge_vec,
        layout.edge_capacity,
        layout.edge_guards(coord_flat.shape[0]),
    )
    graph = NeighborGraph(
        n_node=n_node,
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
    )
    if with_csr or canonicalize:
        graph = attach_edge_csr(
            graph,
            coord_flat.shape[0],
            canonicalize=canonicalize,
            destination_sorted=destination_sorted,
        )
    return graph


def search_tensors(
    positions: torch.Tensor, cell: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Match detached provider dtypes without narrowing either Cartesian input."""
    points = positions.detach()
    if cell is None:
        return points, None
    dtype = torch.promote_types(points.dtype, cell.dtype)
    return points.to(dtype), cell.detach().to(dtype)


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


def image_edges(
    positions: torch.Tensor,
    cell: torch.Tensor | None,
    dst: torch.Tensor,
    src: torch.Tensor,
    shifts: torch.Tensor | None,
    stable_ids: torch.Tensor | None = None,
) -> ImageEdges:
    """Translate wrapped sources before subtracting the center, as in dense search."""
    centers = positions.reshape(-1, 3)
    images = image_positions(positions, cell, src, shifts)
    ids = stable_ids.flatten() if stable_ids is not None else None
    return ImageEdges(centers, dst, src, images, shifts, ids)


def full_image_mask(
    delta: torch.Tensor,
    cell: torch.Tensor | None,
    shifts: torch.Tensor | None,
    cutoff: float,
) -> torch.Tensor:
    """Check physical distances and lattice shells after a wider candidate search."""
    keep = torch.linalg.vector_norm(delta.detach(), dim=-1) <= cutoff
    if cell is not None and shifts is not None:
        # Subtraction at a face can round an image outside the dense
        # lattice table back onto the cutoff.
        bounds = image_bounds(cell.detach(), cutoff)
        keep = keep & (shifts.abs() <= bounds).all(dim=-1)
    return keep


def full_image_graph(
    cutoff: float,
    types: torch.Tensor,
    cell: torch.Tensor | None,
    edges: ImageEdges,
    eligible: torch.Tensor | None = None,
    layout: GraphLayout | None = None,
) -> NeighborGraph:
    """Check the inclusive physical cutoff without compacting the device rows."""
    nf, width = types.shape
    delta = edges.images - edges.centers.index_select(0, edges.dst)
    keep = full_image_mask(delta, cell, edges.image_shifts, cutoff)
    if layout is None:
        layout = GraphLayout()
    if eligible is not None:
        keep = keep & eligible
    index = torch.stack((edges.src, edges.dst))
    if layout.edge_capacity is not None:
        # Capacity limits the physical graph, including no extra shell
        # from the provider's search tolerance.
        index, delta = index[:, keep], delta[keep]
    index, vectors, mask = pad_and_guard_edges(
        index,
        delta,
        layout.edge_capacity,
        layout.edge_guards(nf * width),
    )
    if layout.edge_capacity is None:
        mask = torch.cat((keep, mask[delta.shape[0] :]))
    graph = NeighborGraph(
        types.new_full((nf,), width, dtype=torch.int64),
        index,
        vectors,
        mask,
    )
    return order_full_neighbors(graph, nf * width)


@dataclass(frozen=True, slots=True)
class CandidateRows:
    """Directed image rows with optional fixed physical slot assignments."""

    offsets: torch.Tensor
    source: torch.Tensor
    shifts: torch.Tensor
    stable_ids: torch.Tensor | None
    owned: int | None = None
    first_atom_type: torch.Tensor | None = None
    neighbor_slots: tuple[int, ...] | None = None

    def checked_centers(self, nf: int, width: int, periodic: bool) -> torch.Tensor:
        """Validate frame membership and return the flattened center indices."""
        if not periodic:
            xp_check_all(self.shifts == 0, "Open frames require zero image shifts")
        if self.owned is None:
            torch._check(
                self.offsets.shape[0] == nf * width + 1,
                lambda: "Expected one candidate row per atom slot",
            )
        else:
            torch._check(nf == 1, lambda: "A partition requires exactly one frame")
            torch._check(self.owned >= 0, lambda: "Missing initial candidate offset")
            torch._check(self.owned <= width, lambda: "More centers than atom slots")
        src = self.source
        xp_check_all(
            (self.offsets[0] == 0)
            & (self.offsets[-1] == src.shape[0])
            & (self.offsets[1:] >= self.offsets[:-1]).all(),
            "Candidate offsets must be nondecreasing from zero to the edge count",
        )
        index = torch.arange(src.shape[0], dtype=torch.int64, device=src.device)
        dst = torch.searchsorted(self.offsets[1:], index, right=True)
        xp_check_all(
            src // width == dst // width, "Candidate edges cannot cross frames"
        )
        return dst

    def images(
        self,
        positions: torch.Tensor,
        types: torch.Tensor,
        cell: torch.Tensor | None,
    ) -> ImageEdges:
        """Attach each candidate to its current image before any cutoff."""
        nf, width = types.shape
        if self.neighbor_slots is None:
            dst = self.checked_centers(nf, width, cell is not None)
            # Inference tensors cannot be saved for the force pullback.
            src = self.source.clone() if self.source.is_inference() else self.source
        else:
            dst, src = validate_selected_rows(
                self.offsets,
                self.source,
                self.shifts,
                types,
                cell is not None,
                self.neighbor_slots,
            )
            positions = torch.where((types >= 0)[..., None], positions, 0.0)
        shifts = self.shifts
        if cell is None:
            centers = positions
        else:
            # R = r + w B. The same candidate joins wrapped endpoints
            # through s + w_source - w_center, including across box faces.
            coordinates, lattice = positions.double(), cell.double()
            wraps = cell_indices(coordinates, lattice)
            centers = (coordinates - wraps @ lattice).to(positions.dtype)
            wraps = wraps.reshape(-1, 3).long()
            shifts = shifts + wraps[src] - wraps[dst]
        ids = self.stable_ids
        if ids is not None:
            ids = stable_id_rows(ids, nf, width)
        return image_edges(centers, cell, dst, src, shifts, ids)

    def __call__(
        self,
        atomic: BaseAtomicModel,
        positions: torch.Tensor,
        types: torch.Tensor,
        cell: torch.Tensor | None,
        bounded: bool,
    ) -> NeighborGraph:
        graph = self._select(atomic, positions, types, cell, bounded)
        if self.first_atom_type is not None:
            graph.selection = replace(
                graph.selection, first_atom_type=self.first_atom_type
            )
        if self.owned is not None:
            # A domain contains exactly one physical frame. Keep that
            # extent static for the reduction of its energy share.
            graph.n_node = self.offsets.new_full((1,), types.shape[1])
            graph.n_local = self.offsets.new_full((1,), self.owned)
        return graph

    def _select(
        self,
        atomic: BaseAtomicModel,
        positions: torch.Tensor,
        types: torch.Tensor,
        cell: torch.Tensor | None,
        bounded: bool,
    ) -> NeighborGraph:
        nf, width = types.shape
        edges = self.images(positions, types, cell)
        centers, images = edges.centers, edges.images
        src, dst, shifts = edges.src, edges.dst, edges.image_shifts
        flat = types.flatten()
        keep = (flat[dst] >= 0) & (flat[src] >= 0)
        keep = keep & ((src != dst) | shifts.ne(0).any(dim=-1))
        if not bounded:
            graph = full_image_graph(atomic.get_rcut(), types, cell, edges, keep)
            return apply_pair_exclusion(graph, flat, atomic.pair_excl)
        delta = images - centers[dst]
        distance = torch.linalg.vector_norm(delta.detach(), dim=-1)
        cutoff = atomic.get_rcut()
        precision = atomic.ranked_edge_precision()
        edge_dtype = get_xp_precision(torch, precision) if precision else None
        if self.neighbor_slots is not None:
            occupied = keep & (distance <= cutoff)
            images = torch.where(occupied[:, None], images, centers[dst])
            return ranked_image_graph(
                ImageEdges(centers, dst, src, images),
                types,
                cutoff,
                list(self.neighbor_slots),
                pair_excl=atomic.pair_excl,
                edge_dtype=edge_dtype,
                occupied=occupied,
                assigned_slots=True,
            )
        selected = torch.nonzero(keep & (distance <= cutoff)).flatten()
        owners = src if edges.stable_ids is None else edges.stable_ids[src]
        order = nearest_neighbors(
            dst[selected],
            distance[selected],
            nf * width,
            atomic.get_nsel(),
            owners=owners[selected],
            shifts=shifts[selected] if cell is not None else None,
        )
        selected = selected[order]
        return ranked_image_graph(
            ImageEdges(centers, dst[selected], src[selected], images[selected]),
            types,
            cutoff,
            atomic.get_sel(),
            pair_excl=atomic.pair_excl,
            edge_dtype=edge_dtype,
            sort_neighbors=atomic.need_sorted_nlist_for_lower(),
        )


def _bind_candidates(evaluate: Evaluator, candidates: GraphSearch) -> Evaluator:
    computation = evaluate.computation
    neighborhood = partial(computation.neighborhood, candidates=candidates)
    return replace(
        evaluate,
        computation=replace(computation, neighborhood=neighborhood),
        kernel=None,
    )


def search_image_graph(
    atomic: BaseAtomicModel,
    positions: torch.Tensor,
    types: torch.Tensor,
    cell: torch.Tensor | None,
    method: str,
    search: VesinNeighborSearch | None = None,
) -> NeighborGraph:
    """Recheck provider images at the physical cutoff on the original tensors."""
    from deepmd.execution.search.ase import (
        ase_search_ijs,
    )
    from deepmd.execution.search.cell_list import (
        cell_search_ijs,
    )
    from deepmd.execution.search.nvalchemi_ragged import (
        rectangular_image_pairs,
    )

    cutoff = atomic.get_rcut()
    radius = image_search_radius(cutoff, positions.dtype, cell)
    centers = normalize_coord(positions, cell) if cell is not None else positions
    points, box = search_tensors(centers, cell)
    if method == "nv":
        dst, src, shifts = rectangular_image_pairs(points, types, box, radius)
    elif method in ("cell", "ase"):

        def compute(
            frame: int, points: torch.Tensor, box: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if method == "cell":
                return cell_search_ijs(points, box, radius)
            dst, src, shifts = ase_search_ijs(
                points.numpy(), None if box is None else box.numpy(), radius
            )
            return (
                torch.from_numpy(dst),
                torch.from_numpy(src),
                torch.from_numpy(shifts),
            )

        dst, src, shifts = frame_pairs(
            points.cpu(), None if box is None else box.cpu(), types.cpu() >= 0, compute
        )
        dst, src, shifts = (v.to(points.device) for v in (dst, src, shifts))
    elif method == "vesin":
        from deepmd.execution.search.vesin import (
            VesinNeighborSearch,
            vesin_pairs,
        )

        if search is None:
            search = VesinNeighborSearch(sorted=positions.device.type != "cuda")
        dst, src, shifts = vesin_pairs(
            points, box, radius, search, types >= 0, return_vectors=False
        )
    else:
        raise ValueError(f"Unknown image search {method!r}")
    edges = image_edges(centers, cell, dst, src, shifts)
    graph = full_image_graph(cutoff, types, cell, edges)
    return apply_pair_exclusion(graph, types.flatten(), atomic.pair_excl)


def bind_search(evaluate: Evaluator, *, method: str | None = None) -> Evaluator:
    """Bind differentiable searches for full neighborhoods of physical atoms.

    Ranked neighborhoods use the model's adaptive image search. Complete
    molecules and displaced sites own their respective site construction.
    """
    from deepmd.dpmodel.neighbor.local.neighborhood import (
        AtomicNeighborhood,
        build_ranked_graph,
    )

    local = evaluate.computation.neighborhood
    if method is None and (not isinstance(local, AtomicNeighborhood) or local.bounded):
        return evaluate

    from deepmd.execution.search.method import (
        build_neighbor_graph_for_method,
        resolve_graph_builder,
    )
    from deepmd.execution.search.vesin import (
        VesinNeighborSearch,
    )

    device = evaluate.target.device
    search = VesinNeighborSearch(sorted=device.type != "cuda")
    methods: dict[bool, str] = {}

    requested = "auto" if method is None else method

    def search_graph(
        atomic: BaseAtomicModel,
        positions: torch.Tensor,
        types: torch.Tensor,
        cell: torch.Tensor | None,
        bounded: bool,
    ) -> NeighborGraph:
        if bounded:
            return build_ranked_graph(atomic, positions, types, cell, method=requested)
        nf = types.shape[0]
        single = nf == 1
        if types.numel() and single not in methods:
            methods[single] = resolve_graph_builder(requested, device, nf=nf)
        method = methods[single] if types.numel() else "dense"
        if method == "dense":
            return build_neighbor_graph_for_method(
                method, positions, types, cell, atomic.get_rcut(), atomic.pair_excl
            )
        return search_image_graph(atomic, positions, types, cell, method, search)

    return _bind_candidates(evaluate, search_graph)


def with_candidates(
    evaluate: Evaluator,
    offsets: torch.Tensor,
    source: torch.Tensor,
    image_shifts: torch.Tensor,
    stable_ids: torch.Tensor | None = None,
    *,
    exchange: FrameExchange | None = None,
    first_atom_type: torch.Tensor | None = None,
) -> Evaluator:
    """Bind directed candidates or already selected slots to one calculation.

    In a partition the offsets describe owned centers, with the copies
    following those centers on the physical node axis. In complete frames
    rows follow the flattened padded atom axis. All indices are int64, with
    absolute source slots in the batch. Periodic displacements use the
    unwrapped input positions and shifts in the original lattice basis.
    Stable atom IDs with shape (frames, slots), (frames * slots,) or
    (slots,) for shared rows break distance ties within a frame. By default the input slots supply those
    IDs. The caller must cover every evaluated geometry and supply each
    directed (center, source, image shift) at most once.
    For paired sites, increase the search radius by twice the largest
    magnetic displacement before constructing the candidate rows.
    """
    if evaluate.computation.neighborhood is None:
        raise ValueError("This calculation has no local neighborhood")
    if evaluate.target.layout == "selected":
        if stable_ids is not None or exchange is not None:
            raise ValueError("Selected slots do not accept stable IDs or partitions")
        if evaluate.neighbor_slots is None:
            raise ValueError("This calculation has no selected slot layout")
        rows = CandidateRows(
            offsets,
            source,
            image_shifts,
            None,
            first_atom_type=first_atom_type,
            neighbor_slots=evaluate.neighbor_slots,
        )
        return _bind_candidates(evaluate, rows)
    for value in (offsets, source, image_shifts, stable_ids):
        if value is not None and (
            value.device != evaluate.target.device or value.dtype != torch.int64
        ):
            raise ValueError(
                f"Candidate indices require int64 on {evaluate.target.device}"
            )
    if (
        offsets.ndim != 1
        or source.ndim != 1
        or image_shifts.shape != (source.shape[0], 3)
    ):
        raise ValueError(
            "Expected vectors of offsets and sources, and one 3D shift per edge"
        )
    if exchange is not None:
        computation = evaluate.computation
        evaluate = replace(
            evaluate,
            computation=replace(
                computation, compute=partial(computation.compute, exchange=exchange)
            ),
        )
    owned = offsets.shape[0] - 1 if exchange is not None else None
    rows = CandidateRows(
        offsets, source, image_shifts, stable_ids, owned, first_atom_type
    )
    if evaluate.kernel is not None:
        return replace(evaluate, kernel=partial(evaluate.kernel, candidates=rows))
    return _bind_candidates(evaluate, rows)


def local_frames(frames: AtomicFrames) -> AtomicFrames:
    """Use the bound geometry precision for images and retain the physical cell."""
    if frames.pbc and frames.cell.dtype != frames.positions.dtype:
        return replace(frames, cell=frames.cell.to(frames.positions.dtype))
    return frames


@torch.no_grad()
def build_candidates(
    frames: AtomicFrames, cutoff: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return candidate row offsets, absolute source slots and image shifts.

    Each frame has a common padded width. A reuse buffer may call this
    search at a larger radius than the model's physical cutoff.
    """
    if frames.slot_offsets is not None or not isinstance(frames.pbc, bool):
        raise ValueError("Candidate searches require padded frames with one boundary")
    positions = frames.positions.reshape(frames.nframes, -1, 3)
    nf, width, _ = positions.shape
    types = frames.atom_types.expand(nf, width)
    cell = None
    if frames.pbc:
        cell = local_frames(frames).cell
        validate_cells(cell)
        cell = cell.expand(nf, 3, 3)
    extended, expanded, owners, centers = extend_coordinates(
        positions, types, cell, cutoff
    )
    dst, image, _ = image_candidates(
        extended, expanded, centers, types, cutoff, periodic=cell is not None
    )
    # Cell searches may return edges in image order. Preserve that order
    # within each row when converting the candidate stream to CSR.
    dst, order = dst.sort(stable=True)
    image = image[order]
    offsets = torch.searchsorted(
        dst, torch.arange(nf * width + 1, dtype=torch.int64, device=dst.device)
    )
    batch = dst // width
    src = owners[batch, image]
    if cell is None:
        shifts = src.new_zeros((len(src), 3))
    else:
        axes = image_shifts(image_bounds(cell, cutoff))
        wraps = cell_indices(positions.double(), cell.double()).long()
        shifts = axes[image // width] - wraps[batch, src] + wraps[batch, dst % width]
    return offsets, batch * width + src, shifts


def build_external_graph(
    coord: Array,
    atype: Array,
    box: Array | None,
    rcut: float,
    sel: list[int],
    *,
    neighbor_list: NeighborList | NewPrimitiveNeighborList | ImageEdges,
    pair_excl: PairExclusions | None,
    edge_dtype: Any,
    coord_dtype: Any,
    sort_neighbors: bool,
    mixed_types: bool = True,
    with_csr: bool = False,
) -> NeighborGraph:
    """Build a bounded graph from image pairs or an external candidate list.

    ASE searches NumPy arrays on the host. Other backends supply its
    preselected image pairs as ImageEdges. An extended-coordinate provider
    supplies either candidates before pair exclusions or SelectedSlots
    with the final physical order and vacancies.
    """
    xp = array_api_compat.array_namespace(coord, atype)
    distance = occupied = None
    species_slots = False
    if not isinstance(neighbor_list, (NeighborList, ImageEdges)):
        if not array_api_compat.is_numpy_array(coord):
            raise TypeError("ASE requires NumPy inputs or precomputed ImageEdges.")
        from deepmd.execution.search.ase import (
            ase_image_edges,
        )

        neighbor_list = ase_image_edges(
            neighbor_list, coord, atype, box, rcut, limit=sum(sel)
        )
    if isinstance(neighbor_list, ImageEdges):
        edges = neighbor_list
        # Rounding in the model's distance calculation can change ties and
        # cutoff membership after the original search selected the images.
        distance = xp.linalg.vector_norm(
            edges.images - xp_take_rows(edges.centers, edges.dst), axis=-1
        )
    else:
        nf, nloc = atype.shape
        result = neighbor_list.build(
            xp.reshape(coord, (nf, nloc, 3)), atype, box, rcut, sel
        )
        selected = isinstance(result, SelectedSlots)
        species_slots = isinstance(result, SelectedTypeSlots)
        if species_slots:
            if mixed_types or sort_neighbors or result.slots.shape[-1] != sum(sel):
                raise ValueError("Expected complete final species blocks")
            _check_type_slots(result, atype, sel)
        if selected:
            sort_neighbors = False
        edges, occupied = _candidate_images(
            *result, box, rcut, sum(sel), selected=selected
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
        occupied=occupied,
        distance=distance,
        mixed_types=mixed_types,
        assigned_slots=species_slots,
        with_csr=with_csr,
    )


def _check_type_slots(result: SelectedTypeSlots, atype: Array, sel: list[int]) -> None:
    """Check extended image indices against their declared species blocks."""
    xp = array_api_compat.array_namespace(result.slots)
    nf, nloc, width = result.slots.shape
    rows = xp.reshape(result.slots, (nf, nloc * width))
    xp_check_all(
        (rows >= -1) & (rows < result.types.shape[1]),
        "Selected source is outside the image table",
    )
    indices = xp.where(rows >= 0, rows, 0)
    types = xp.take_along_axis(result.types, indices, axis=1)
    owners = xp.take_along_axis(result.owners, indices, axis=1)
    xp_check_all(
        (rows < 0) | ((owners >= 0) & (owners < nloc)),
        "Selected image requires a local owner",
    )
    local = xp.take_along_axis(atype, xp.where(rows < 0, 0, owners), axis=1)
    types = xp.reshape(types, result.slots.shape)
    xp_check_all(
        (result.slots < 0)
        | ((atype[:, :, None] >= 0) & (types == xp.reshape(local, types.shape))),
        "Selected images must match their physical atom types",
    )
    start = 0
    for species, size in enumerate(sel):
        block = slice(start, start + size)
        xp_check_all(
            (result.slots[:, :, block] < 0) | (types[:, :, block] == species),
            "Selected source type does not match its slot block",
        )
        start += size


def _candidate_images(
    positions: Array,
    types: Array,
    rows: Array,
    owners: Array,
    box: Array | None,
    rcut: float,
    limit: int,
    *,
    selected: bool,
) -> tuple[ImageEdges, Array]:
    """Rank candidates or retain the original columns of physical slots."""
    xp = array_api_compat.array_namespace(positions)
    nf, nloc, width = rows.shape
    nall = owners.shape[1]
    positions = xp.reshape(positions, (nf, nall, 3))
    centers = xp.reshape(positions[:, :nloc, :], (-1, 3))
    if selected and width > limit:
        raise ValueError(f"Expected at most {limit} selected slots, got {width}.")
    width = min(width, limit)
    rows = format_nlist(
        positions,
        rows,
        width,
        rcut,
        extra_nlist_sort=not selected,
        real_atoms=(types >= 0) & (owners >= 0) & (owners < nloc),
        owners=owners,
        box=box,
    )
    rows = xp.reshape(rows, (nf * nloc, width))
    valid = rows >= 0
    if selected and width:
        columns = xp.arange(width, dtype=xp.int64, device=array_api_compat.device(rows))
        stop = xp.max(xp.where(valid, columns + 1, 0), axis=1)
        valid = columns < stop[:, None]
    dst, slot = xp.nonzero(valid)
    image = xp_take_rows(xp.reshape(rows, (-1,)), dst * width + slot)
    # A hole carries its center's position at every precision. An unrelated
    # atom can be a nonfinite placeholder even in a row with valid neighbors.
    occupied = image >= 0
    lookup, src, occupied = _mapped_images(
        owners, nloc, dst, xp.where(occupied, image, dst % nloc), occupied
    )
    source = xp_take_rows(xp.reshape(positions, (-1, 3)), lookup)
    return ImageEdges(centers, dst, src, source), occupied
