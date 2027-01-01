# SPDX-License-Identifier: LGPL-3.0-or-later
"""Single-domain candidate rows with differentiable periodic displacements."""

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

from deepmd.dpmodel.array_api import (
    xp_check_all,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    apply_pair_exclusion,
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
    image_translations,
)
from deepmd.dpmodel.precision import (
    get_xp_precision,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.atomic_model.base_atomic_model import (
        BaseAtomicModel,
    )
    from deepmd.execution.binding import (
        Evaluator,
    )
    from deepmd.structures import (
        AtomicFrames,
    )


@dataclass(frozen=True, slots=True)
class _Candidates:
    offsets: torch.Tensor
    source: torch.Tensor
    shifts: torch.Tensor
    stable_ids: torch.Tensor | None

    def _centers(self, nf: int, width: int) -> torch.Tensor:
        torch._check(
            self.offsets.shape[0] == nf * width + 1,
            lambda: "Expected one candidate row per atom slot",
        )
        if self.stable_ids is not None and self.stable_ids.shape not in (
            (nf, width),
            (nf * width,),
        ):
            raise ValueError("Expected one stable atom ID per frame and slot")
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
        dst = self._centers(nf, width)
        # The position gather saves source indices for the force pullback.
        # Inference tensors cannot be saved on the differentiation tape.
        src = self.source.clone() if self.source.is_inference() else self.source
        shifts = self.shifts
        if cell is None:
            xp_check_all(shifts == 0, "Open frames require zero image shifts")
            centers = positions.reshape(-1, 3)
            images = centers[src]
        else:
            # R = r + w B. The same candidate joins wrapped endpoints
            # through s + w_source - w_center, including across box faces.
            wraps = cell_indices(positions.double(), cell.double())
            centers = (positions.double() - wraps @ cell.double()).to(positions.dtype)
            centers = centers.reshape(-1, 3)
            wraps = wraps.reshape(-1, 3).long()
            shifts = shifts + wraps[src] - wraps[dst]
            images = centers[src] + image_translations(shifts, cell[dst // width])
        ids = self.stable_ids.flatten() if self.stable_ids is not None else None
        return ImageEdges(centers, dst, src, images, shifts, ids)

    def __call__(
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
        delta = images - centers[dst]
        distance = torch.linalg.vector_norm(delta.detach(), dim=-1)
        cutoff = atomic.get_rcut()
        selected = torch.nonzero(keep & (distance <= cutoff)).flatten()
        if bounded:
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
        edges, vectors, mask = pad_and_guard_edges(
            torch.stack((src[selected], dst[selected])), delta[selected], None
        )
        graph = NeighborGraph(
            torch.full((nf,), width, dtype=torch.int64, device=types.device),
            edges,
            vectors,
            mask,
        )
        return apply_pair_exclusion(graph, flat, atomic.pair_excl)


def with_candidates(
    evaluate: Evaluator,
    offsets: torch.Tensor,
    source: torch.Tensor,
    image_shifts: torch.Tensor,
    stable_ids: torch.Tensor | None = None,
) -> Evaluator:
    """Bind directed candidate images to one whole-frame calculation.

    Rows follow the flattened padded atom axis. All indices are int64, with
    absolute source slots in the batch. Periodic displacements use the
    unwrapped input positions and shifts in the original lattice basis.
    Stable atom IDs with shape (frames, slots) or (frames * slots,) break
    distance ties within a frame. By default the input slots supply those
    IDs. The caller must cover every evaluated geometry and supply each
    directed (center, source, image shift) at most once.
    For paired sites, increase the search radius by twice the largest
    magnetic displacement before constructing the candidate rows.
    """
    computation = evaluate.computation
    if computation.neighborhood is None:
        raise ValueError("This calculation has no local neighborhood")
    for value in (offsets, source, image_shifts, stable_ids):
        if value is not None and (
            value.device != evaluate.target or value.dtype != torch.int64
        ):
            raise ValueError(f"Candidate indices require int64 on {evaluate.target}")
    if (
        offsets.ndim != 1
        or source.ndim != 1
        or image_shifts.shape != (source.shape[0], 3)
    ):
        raise ValueError(
            "Expected vectors of offsets and sources, and one 3D shift per edge"
        )
    candidates = _Candidates(offsets, source, image_shifts, stable_ids)
    neighborhood = partial(computation.neighborhood, candidates=candidates)
    return replace(
        evaluate, computation=replace(computation, neighborhood=neighborhood)
    )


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
    cell = frames.cell.expand(nf, 3, 3) if frames.pbc else None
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
