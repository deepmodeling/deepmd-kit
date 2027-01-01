# SPDX-License-Identifier: LGPL-3.0-or-later
"""Vesin graph builders for differentiable and compact deployment inputs.

Generic graphs recompute displacements from local neighbor pairs and periodic
image shifts, preserving coordinate and cell derivatives. Compact canonical
graphs use Vesin's detached displacements for exported models with explicit
forces. Both layouts retain every active neighbor within the exact cutoff.

Vesin searches individual frames. Each can reuse its own storage and
Verlet candidates between evaluations.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExclusions,
    )
    from deepmd.dpmodel.neighbor.graph import (
        GraphLayout,
        NeighborGraph,
    )

import torch

from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)
from deepmd.execution.neighbor.canonical_graph import (
    CanonicalGraph,
    canonical_graph_from_pairs,
)
from deepmd.execution.neighbor.edge_list import (
    build_neighbor_graph_from_frames,
    search_frames,
)
from deepmd.execution.neighbor.vesin.search import (
    VesinNeighborSearch,
    require_vesin_available,
)


def _wrapped_coordinates(coord: torch.Tensor, box: torch.Tensor | None) -> torch.Tensor:
    # Vesin represents lattice shifts with bounded integer indices. Use
    # the same wrapped endpoints for search and differentiable reconstruction.
    if box is None or not coord.numel():
        return coord
    cells = box.reshape(-1, 3, 3)
    wrapped = normalize_coord(coord.reshape(cells.shape[0], -1, 3), cells)
    return wrapped.reshape_as(coord)


def build_neighbor_graph_vesin(
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    layout: GraphLayout | None = None,
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
    pair_excl: PairExclusions | None = None,
    compact: bool = False,
    search: VesinNeighborSearch | None = None,
) -> NeighborGraph:
    """Use ``vesin_torch`` to find all local pairs and their images within the cutoff.

    Parameters
    ----------
    coord : torch.Tensor
        Coordinates with shape (nf, nloc, 3) or (nf, nloc * 3).
    atype : torch.Tensor
        Atom types with shape ``(nf, nloc)``.
    box : torch.Tensor or None
        Simulation cells with shape ``(nf, 3, 3)``.
    rcut : float
        Cutoff radius.
    layout : GraphLayout or None
        Edge-axis length policy.
    with_csr : bool
        Whether to construct destination/source CSR views.
    canonicalize : bool
        Whether to reorder every edge field into destination-major form. Implies
        ``with_csr=True``.
    pair_excl
        Optional :class:`~deepmd.dpmodel.neighbor.exclusions.PairExclusions`
        applied after the search. By default all geometrically valid edges
        are retained.
    compact
        With a nonempty exclusion list, remove masked edges from storage
        if True. If False, retain the slots and mark excluded pairs inactive.
    search
        Optional persistent search shared across evaluations. Its skin only
        controls candidate reuse; the returned graph retains the exact cutoff.

    Returns
    -------
    graph
        The full neighborhood of the local atoms.
    """
    require_vesin_available(coord.device)
    if search is None:
        search = VesinNeighborSearch(
            sorted=(with_csr or canonicalize) and coord.device.type == "cpu"
        )

    def search_frame(
        frame: int, positions: torch.Tensor, cell: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return search.compute(positions, cell, rcut, frame=frame)

    return build_neighbor_graph_from_frames(
        _wrapped_coordinates(coord, box),
        atype,
        box,
        layout,
        search_frame,
        destination_sorted=search.sorted,
        pair_excl=pair_excl,
        compact=compact,
        with_csr=with_csr,
        canonicalize=canonicalize,
    )


def vesin_pairs(
    coord: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    search: VesinNeighborSearch,
    node_mask: torch.Tensor | None,
    *,
    return_vectors: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lift the physical endpoints into the flattened rectangular atom axis."""

    def compute(
        frame: int, points: torch.Tensor, cell: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return search.compute(
            points, cell, rcut, frame=frame, return_vectors=return_vectors
        )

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


def build_canonical_graph_vesin(
    coord: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    search: VesinNeighborSearch,
    node_mask: torch.Tensor | None = None,
    *,
    with_source_csr: bool = True,
) -> CanonicalGraph:
    """Build the compact deployment graph directly from Vesin displacements.

    Parameters
    ----------
    coord : torch.Tensor
        Coordinates in angstrom with shape (nf, nloc, 3).
    box : torch.Tensor or None
        Cells in angstrom with shape (nf, 3, 3), or non-periodic boundaries.
    rcut : float
        Neighbor cutoff radius in angstrom.
    search : VesinNeighborSearch
        Persistent search with independent candidate storage for each frame.
    node_mask : torch.Tensor or None
        Active-node mask with shape (nf, nloc), on the coordinate device.
        None includes all nodes. Inactive nodes remain in the node axis but
        have no incoming or outgoing edges.
    with_source_csr : bool
        Build source ordering when required by the evaluator or per-atom
        virials. Otherwise, ``False`` leaves two-entry zero placeholders.

    Returns
    -------
    CanonicalGraph
        Local graph with exact-cutoff float32 geometry, destination CSR, and
        optional source CSR. Geometry is detached; this builder serves exported
        models with explicit forces.
    """
    nf, nloc, _ = coord.shape
    center, source, edge_vec = vesin_pairs(
        _wrapped_coordinates(coord, box),
        box,
        rcut,
        search,
        node_mask,
        return_vectors=True,
    )
    return canonical_graph_from_pairs(
        center,
        source,
        edge_vec,
        torch.full((nf,), nloc, dtype=torch.int64, device=coord.device),
        nf * nloc,
        with_source_csr=with_source_csr,
        destination_sorted=search.sorted,
    )
