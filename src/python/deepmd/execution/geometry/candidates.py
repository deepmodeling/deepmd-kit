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
    ImageEdges,
    ImageRows,
    stable_id_rows,
    validate_selected_rows,
)
from deepmd.dpmodel.neighbor.local.dense import (
    extend_coordinates,
    image_candidates,
    image_shifts,
)
from deepmd.dpmodel.neighbor.local.graph import (
    GraphLayout,
    NeighborGraph,
    pad_and_guard_edges,
)
from deepmd.dpmodel.neighbor.local.images import (
    image_bounds,
)
from deepmd.dpmodel.neighbor.local.selection import (
    full_image_graph,
    full_image_mask,
    rank_image_rows,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
    finalize_neighbor_graph,
    order_full_neighbors,
)
from deepmd.execution.search.dense import (
    candidate_radius,
)
from deepmd.tensors.array_api import (
    xp_asarray_nodetach,
    xp_check_all,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.dpmodel.neighbor.local.neighborhood import (
        CandidateSearch,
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
    cutoff: float | None = None,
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
    cutoff
        Physical cutoff for a candidate stream. Omit for preselected edges.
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
    dev = coord.device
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
    if box is not None:
        box = xp_asarray_nodetach(xp, box, device=dev)
        box = xp.reshape(box, (nf, 3, 3))
        box_per_edge = box if nf == 1 else xp.take(box, nframe_id, axis=0)
        S = xp.asarray(S, device=dev, dtype=xp.int64)
        r_j = r_j + image_translations(S, box_per_edge)
    edge_vec = r_j - r_i
    if cutoff is not None:
        keep = full_image_mask(edge_vec, box, S, nframe_id, cutoff)
        i_flat, j_flat, edge_vec = i_flat[keep], j_flat[keep], edge_vec[keep]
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


@dataclass(frozen=True, slots=True)
class ImageCandidates:
    """Periodic neighbor candidates on a rectangular frame-major atom axis."""

    coord: torch.Tensor
    cell: torch.Tensor | None
    dst: torch.Tensor
    src: torch.Tensor
    shifts: torch.Tensor | None
    counts: torch.Tensor
    destination_sorted: bool
    width: int | None = None

    def images(self) -> ImageEdges:
        """Attach source coordinates without discarding the row layout."""
        return ImageEdges(
            self.coord.reshape(-1, 3),
            self.dst,
            self.src,
            image_positions(self.coord, self.cell, self.src, self.shifts),
            self.shifts,
            rows=ImageRows(self.counts, self.destination_sorted, self.width),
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
            ids, slots = rank_image_rows(self.images(), self.cell, nloc, rcut, limit)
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
            translation = image_translations(wraps, lattice[:, None])
            centers = (coordinates - translation).to(positions.dtype)
            wraps = wraps.reshape(-1, 3).long()
            shifts = shifts + wraps[src] - wraps[dst]
        ids = self.stable_ids
        if ids is not None:
            ids = stable_id_rows(ids, nf, width)
        return image_edges(centers, cell, dst, src, shifts, ids)


def _bind_candidates(evaluate: Evaluator, candidates: CandidateSearch) -> Evaluator:
    computation = evaluate.computation
    local = computation.neighborhood
    assert local is not None

    def neighborhood(
        frames: AtomicFrames,
    ) -> tuple[NeighborGraph, torch.Tensor, torch.Tensor]:
        graph, types, index = local(frames, candidates=candidates)
        if not computation.bounded_neighbors:
            graph = order_full_neighbors(graph, types.numel())
        return graph, types, index

    return replace(
        evaluate,
        computation=replace(computation, neighborhood=neighborhood),
        kernel=None,
    )


@dataclass(frozen=True, slots=True)
class FrameSearch:
    """A complete image search bound to one physical cutoff and backend."""

    cutoff: float
    method: str
    vesin: VesinNeighborSearch
    owned = first_atom_type = neighbor_slots = None

    def images(
        self, positions: torch.Tensor, types: torch.Tensor, cell: torch.Tensor | None
    ) -> ImageEdges:
        return search_images(
            positions, types, cell, self.cutoff, self.method, self.vesin
        )


def search_images(
    positions: torch.Tensor,
    types: torch.Tensor,
    cell: torch.Tensor | None,
    cutoff: float,
    method: str,
    search: VesinNeighborSearch | None,
) -> ImageEdges:
    """Return all source images from a device or host search."""
    from deepmd.execution.search.cell_list import (
        cell_search_ijs,
    )
    from deepmd.execution.search.nvalchemi_ragged import (
        rectangular_image_pairs,
    )
    from deepmd.execution.search.vesin import (
        vesin_pairs,
    )

    types = torch.as_tensor(types, device=positions.device)
    if types.ndim == 1:
        types = types[None]
    nf = types.shape[0]
    positions = positions.reshape(*types.shape, 3)
    if cell is not None:
        cell = cell.reshape(nf, 3, 3)
        positions = normalize_coord(positions, cell)
    radius = image_search_radius(cutoff, positions.dtype, cell)
    points, box = search_tensors(positions, cell)
    if method == "nv":
        dst, src, shifts = rectangular_image_pairs(points, types, box, radius)
    elif method in ("cell", "ase"):

        def compute(
            frame: int, points: torch.Tensor, box: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if method == "cell":
                return cell_search_ijs(points, box, radius)
            from deepmd.execution.search.ase import (
                ase_search_ijs,
            )

            i, j, shifts = ase_search_ijs(
                points.numpy(), None if box is None else box.numpy(), radius
            )
            return torch.as_tensor(i), torch.as_tensor(j), torch.as_tensor(shifts)

        dst, src, shifts = frame_pairs(
            points.cpu(), None if box is None else box.cpu(), types.cpu() >= 0, compute
        )
        dst, src, shifts = (v.to(points.device) for v in (dst, src, shifts))
    elif method == "vesin":
        assert search is not None
        dst, src, shifts = vesin_pairs(
            points, box, radius, search, types >= 0, return_vectors=False
        )
    else:
        raise ValueError(f"Unknown image search {method!r}")
    return image_edges(positions, cell, dst, src, shifts)


def search_image_graph(
    positions: torch.Tensor,
    types: torch.Tensor,
    cell: torch.Tensor | None,
    cutoff: float,
    method: str,
    *,
    search: VesinNeighborSearch | None = None,
    layout: GraphLayout | None = None,
    pair_excl: PairExclusions | None = None,
    compact: bool = False,
    with_csr: bool = False,
    canonicalize: bool = False,
) -> NeighborGraph:
    """Select provider images on wrapped endpoints at the physical precision."""
    types = torch.as_tensor(types, device=positions.device)
    if types.ndim == 1:
        types = types[None]
    if cell is not None:
        cell = cell.reshape(types.shape[0], 3, 3)
    edges = search_images(positions, types, cell, cutoff, method, search)
    graph = full_image_graph(cutoff, types, cell, edges, layout=layout)
    graph = order_full_neighbors(graph, types.numel())
    return finalize_neighbor_graph(
        graph,
        types.numel(),
        atype=types,
        pair_excl=pair_excl,
        compact=compact,
        with_csr=with_csr,
        canonicalize=canonicalize or (with_csr and compact),
    )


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
