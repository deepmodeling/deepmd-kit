# SPDX-License-Identifier: LGPL-3.0-or-later
"""Vesin graph builders for differentiable and compact deployment inputs.

Generic graphs recompute displacements from local neighbor pairs and periodic
image shifts, preserving coordinate and cell derivatives. Compact canonical
graphs use Vesin's detached displacements for exported models with explicit
forces. Both layouts retain every active neighbor within the exact cutoff.

Vesin's API is single-system, so this builder loops over frames in Python.
It is intended for ``nf == 1`` inference and CPU use. Inference ``neighbor_graph_method="auto"``
(:func:`~deepmd.execution.neighbor.graph_builder.resolve_auto_graph_builder`) prefers
vesin for single-frame CUDA inputs; multi-frame batches stay on ``nv``/``dense``.
Training auto never selects vesin. Prefer ``nv`` (:mod:`.nv_graph_builder`) for batched
multi-frame GPU work, which batches all frames in one kernel.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )
    from deepmd.dpmodel.neighbor.graph import (
        GraphLayout,
        NeighborGraph,
    )

import torch

from deepmd.execution.neighbor.canonical_graph import (
    CanonicalGraph,
    canonical_graph_from_pairs,
)
from deepmd.execution.neighbor.graph_builder import (
    build_neighbor_graph_from_frames,
)
from deepmd.execution.neighbor.vesin_neighbor_list import (
    is_vesin_torch_available,
)
from deepmd.execution.neighbor.vesin_search import (
    VesinNeighborSearch,
)


def build_neighbor_graph_vesin(
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    layout: GraphLayout | None = None,
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
    pair_excl: PairExcludeMask | None = None,
    compact: bool = False,
    search: VesinNeighborSearch | None = None,
) -> NeighborGraph:
    """Build a CARRY-ALL NeighborGraph using vesin.torch's O(N) cell list.

    Mirrors :func:`deepmd.dpmodel.neighbor.graph.build_neighbor_graph_ase`
    but runs on the input tensor's device via ``vesin.torch``.

    Parameters
    ----------
    coord : torch.Tensor
        Coordinates with shape ``(nf, nloc, 3)``.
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
        Optional :class:`~deepmd.dpmodel.neighbor.graph.graph.PairExcludeMask`
        for model-level ``pair_exclude_types``. When given,
        :func:`apply_pair_exclusion` is applied after the geometric search. ``None``
        (default) leaves all geometrically valid edges present.
    compact
        Passed to :func:`apply_pair_exclusion`; see that function for details.
        Ignored when ``pair_excl`` is ``None``.
    search
        Optional persistent search shared across evaluations. Its skin only
        controls candidate reuse; the returned graph retains the exact cutoff.

    Returns
    -------
    graph
        The carry-all :class:`NeighborGraph` over the LOCAL atoms.
    """
    if not is_vesin_torch_available():
        raise ImportError(
            "build_neighbor_graph_vesin requires vesin[torch]; "
            "install with `pip install vesin[torch]` or use neighbor_graph_method='dense'."
        )

    if search is None:
        search = VesinNeighborSearch(
            sorted=(with_csr or canonicalize) and not coord.is_cuda
        )

    def search_frame(
        frame: int, positions: torch.Tensor, cell: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return search.compute(positions, cell, rcut, frame=frame)

    return build_neighbor_graph_from_frames(
        coord,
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
        Whether to build the source CSR. ``False`` leaves two-entry zero
        placeholders for consumers that decline the per-atom virial.

    Returns
    -------
    CanonicalGraph
        Local graph with exact-cutoff float32 geometry, destination CSR, and
        optional source CSR. Geometry is detached; this builder serves exported
        models with explicit forces.
    """
    nf, nloc, _ = coord.shape
    centers, sources, vectors = [], [], []
    for frame in range(nf):
        if nloc == 0:
            break
        center, source, edge_vec = search.compute(
            coord[frame],
            box[frame] if box is not None else None,
            rcut,
            frame=frame,
            return_vectors=True,
        )
        if node_mask is not None:
            active = node_mask[frame, center] & node_mask[frame, source]
            indices = torch.nonzero(active, as_tuple=False).flatten()
            center = center.index_select(0, indices)
            source = source.index_select(0, indices)
            edge_vec = edge_vec.index_select(0, indices)
        if frame:
            center = center + frame * nloc
            source = source + frame * nloc
        centers.append(center)
        sources.append(source)
        vectors.append(edge_vec)
    if not centers:
        center = torch.empty(0, dtype=torch.int64, device=coord.device)
        source = torch.empty_like(center)
        edge_vec = coord.new_empty((0, 3))
    elif nf > 1:
        center = torch.cat(centers)
        source = torch.cat(sources)
        edge_vec = torch.cat(vectors)
    return canonical_graph_from_pairs(
        center,
        source,
        edge_vec,
        torch.full((nf,), nloc, dtype=torch.int64, device=coord.device),
        nf * nloc,
        with_source_csr=with_source_csr,
        destination_sorted=search.sorted,
    )
