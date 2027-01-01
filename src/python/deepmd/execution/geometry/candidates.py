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

import torch

from deepmd.atomistic.cell import (
    validate_cells,
)
from deepmd.atomistic.neighbors import (
    stable_id_rows,
)
from deepmd.dpmodel.array_api import (
    xp_check_all,
)
from deepmd.dpmodel.atomic_model.geometry import (
    AtomicNeighborhood,
    GraphSearch,
    build_ranked_graph,
)
from deepmd.dpmodel.neighbor.graph import (
    GraphLayout,
    NeighborGraph,
    apply_pair_exclusion,
    build_neighbor_graph,
    pad_and_guard_edges,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
    image_candidates,
    ranked_image_graph,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    nearest_neighbors,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_coordinates,
)
from deepmd.dpmodel.neighbor.region import (
    cell_indices,
    image_bounds,
    image_shifts,
    normalize_coord,
)
from deepmd.dpmodel.precision import (
    get_xp_precision,
)
from deepmd.execution.neighbor.edge_list import (
    frame_pairs,
    image_positions,
    image_search_radius,
    order_full_neighbors,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.atomic_model.base_atomic_model import (
        BaseAtomicModel,
    )
    from deepmd.dpmodel.computation import (
        FrameExchange,
    )
    from deepmd.execution.binding import (
        Evaluator,
    )
    from deepmd.structures import (
        AtomicFrames,
    )


def _images(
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


def _full_graph(
    atomic: BaseAtomicModel,
    types: torch.Tensor,
    cell: torch.Tensor | None,
    edges: ImageEdges,
    eligible: torch.Tensor | None = None,
) -> NeighborGraph:
    """Check the inclusive physical cutoff without compacting the device rows."""
    nf, width = types.shape
    delta = edges.images - edges.centers.index_select(0, edges.dst)
    cutoff = atomic.get_rcut()
    keep = torch.linalg.vector_norm(delta.detach(), dim=-1) <= cutoff
    if eligible is not None:
        keep = keep & eligible
    if cell is not None and edges.image_shifts is not None:
        # A wider search can reach one shell beyond the dense image table.
        # Subtraction at a face can round such an image back onto the cutoff.
        bounds = image_bounds(cell.detach(), cutoff)
        keep = keep & (edges.image_shifts.abs() <= bounds).all(dim=-1)
    index, vectors, mask = pad_and_guard_edges(
        torch.stack((edges.src, edges.dst)),
        delta,
        None,
        GraphLayout().edge_guards(nf * width),
    )
    graph = NeighborGraph(
        types.new_full((nf,), width, dtype=torch.int64),
        index,
        vectors,
        torch.cat((keep, mask[delta.shape[0] :])),
    )
    graph = order_full_neighbors(graph, nf * width)
    return apply_pair_exclusion(graph, types.flatten(), atomic.pair_excl)


@dataclass(frozen=True, slots=True)
class CandidateRows:
    """Directed source rows and image shifts for one batch or partition."""

    offsets: torch.Tensor
    source: torch.Tensor
    shifts: torch.Tensor
    stable_ids: torch.Tensor | None
    owned: int | None = None
    first_atom_type: torch.Tensor | None = None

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
        dst = self.checked_centers(nf, width, cell is not None)
        # The position gather saves source indices for the force pullback.
        # Inference tensors cannot be saved on the differentiation tape.
        src = self.source.clone() if self.source.is_inference() else self.source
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
        return _images(centers, cell, dst, src, shifts, ids)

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
            return _full_graph(atomic, types, cell, edges, keep)
        delta = images - centers[dst]
        distance = torch.linalg.vector_norm(delta.detach(), dim=-1)
        cutoff = atomic.get_rcut()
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
        precision = atomic.ranked_edge_precision()
        return ranked_image_graph(
            ImageEdges(centers, dst[selected], src[selected], images[selected]),
            types,
            cutoff,
            atomic.get_sel(),
            pair_excl=atomic.pair_excl,
            edge_dtype=get_xp_precision(torch, precision) if precision else None,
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


def bind_search(evaluate: Evaluator, *, method: str | None = None) -> Evaluator:
    """Bind differentiable searches for full neighborhoods of physical atoms.

    Ranked neighborhoods use the model's adaptive image search. Complete
    molecules and displaced sites own their respective site construction.
    """
    local = evaluate.computation.neighborhood
    if method is None and (not isinstance(local, AtomicNeighborhood) or local.bounded):
        return evaluate

    from deepmd.execution.neighbor.cell_graph_builder import (
        cell_search_ijs,
    )
    from deepmd.execution.neighbor.graph_builder import (
        resolve_graph_builder,
    )
    from deepmd.execution.neighbor.nvalchemi.ragged import (
        rectangular_image_pairs,
    )
    from deepmd.execution.neighbor.vesin.search import (
        VesinNeighborSearch,
    )

    device = evaluate.target.device
    search = VesinNeighborSearch(sorted=device.type != "cuda")
    methods: dict[bool, str] = {}

    requested = method or "auto"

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
        cutoff = atomic.get_rcut()
        if method == "dense":
            # Dense images already use the inclusive test. Expanding the
            # radius by one ulp can add a complete lattice shell.
            return build_neighbor_graph(
                positions, types, cell, cutoff, pair_excl=atomic.pair_excl
            )
        radius = image_search_radius(cutoff, positions.dtype, cell)
        centers = normalize_coord(positions, cell) if cell is not None else positions
        # Providers require a single dtype. Select images without reducing
        # either input's precision, then use the original Cartesian tensors.
        points, box = centers.detach(), None if cell is None else cell.detach()
        if box is not None and points.dtype != box.dtype:
            dtype = torch.promote_types(points.dtype, box.dtype)
            points, box = points.to(dtype), box.to(dtype)
        if method == "nv":
            dst, src, shifts = rectangular_image_pairs(points, types, box, radius)
        else:

            def compute(
                frame: int, points: torch.Tensor, box: torch.Tensor | None
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                if method == "cell":
                    return cell_search_ijs(points, box, radius)
                return search.compute(points, box, radius, frame=frame)

            dst, src, shifts = frame_pairs(points, box, types >= 0, compute)
        edges = _images(centers, cell, dst, src, shifts)
        return _full_graph(atomic, types, cell, edges)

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
    """Bind directed candidate images to one calculation.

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
        validate_cells(frames.cell)
        cell = frames.cell.expand(nf, 3, 3)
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
