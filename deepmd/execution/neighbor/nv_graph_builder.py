# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full neighbor graphs from batched nvalchemiops searches.

The search returns a matrix over the real atoms of a rectangular batch.
The graph builder restores frame-local indices and computes differentiable
edge displacements from the same periodic images used by the search.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )

import torch

from deepmd.dpmodel.neighbor.graph import (
    GraphLayout,
    NeighborGraph,
    neighbor_graph_from_ijs,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    finalize_neighbor_graph,
)
from deepmd.execution.neighbor.edge_list import (
    neighbor_matrix_edges,
)
from deepmd.execution.neighbor.nv_nlist import (
    nv_search_matrix,
    require_nv_available,
)


def nv_matrix_to_ijs(
    neighbor_matrix: torch.Tensor,
    num_neighbors: torch.Tensor,
    shifts: torch.Tensor,
    nloc: int,
    node_index: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode nvalchemiops' dense neighbor matrix to a sparse edge list.

    Parameters
    ----------
    neighbor_matrix
        (total_atoms, max_neighbors) int; ``neighbor_matrix[dst, slot] = src``,
        both flattened search indices in ``[0, total_atoms)``. Frames are
        batch-isolated: a neighbor always shares its center's frame.
    num_neighbors
        (total_atoms,) int, valid slot count per center.
    shifts
        (total_atoms, max_neighbors, 3) int periodic image shifts per slot.
    nloc
        Atoms per frame of the rectangular batch the indices are reported on.
    node_index
        (total_atoms,) int, position of each searched atom in that rectangular
        batch. Given when the search ran over a subset of the batch, such as
        its real atoms alone; ``None`` when it ran over every slot, in which
        case the search index and the batch position coincide.

    Returns
    -------
    center_local
        (E,) int64 per-frame local center index ``i``.
    src_local
        (E,) int64 per-frame local neighbor index ``j``.
    shift
        (E, 3) int64 periodic image shift ``S``.
    frame_idx
        (E,) int64 frame of each edge.
    """
    _, dst, src, shift = neighbor_matrix_edges(neighbor_matrix, num_neighbors, shifts)
    shift = shift.to(torch.int64)
    if node_index is not None:
        # Lift both endpoints from the search axis back onto the rectangular
        # batch, so that the frame and local indices below are the ones every
        # other builder reports and the caller needs no special case.
        dst = node_index.index_select(0, dst)
        src = node_index.index_select(0, src)
    frame_idx = (dst // nloc).to(torch.int64)  # frame of the edge
    center_local = (dst % nloc).to(torch.int64)  # i = center
    src_local = (src % nloc).to(torch.int64)  # j = neighbor
    return center_local, src_local, shift, frame_idx


def build_neighbor_graph_nv(
    coord: Any,
    atype: Any,
    box: Any | None,
    rcut: float,
    layout: GraphLayout | None = None,
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
    pair_excl: PairExcludeMask | None = None,
    compact: bool = False,
) -> NeighborGraph:
    """Build a CARRY-ALL NeighborGraph using nvalchemiops' GPU cell list.

    Parameters
    ----------
    coord
        (nf, nloc, 3) or (nf, nloc*3) local coordinates (CUDA tensor).
    atype
        (nf, nloc) local atom types (carried for API parity).
    box
        (nf, 3, 3) simulation cell, or ``None`` for non-periodic.
    rcut
        cutoff radius.
    layout
        edge-axis length policy; ``None`` => dynamic with ``min_edges`` guards.
    with_csr
        Whether to construct destination/source CSR views for a consumer that
        requires edge-grouped reductions.
    canonicalize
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

    Returns
    -------
    graph
        The carry-all :class:`NeighborGraph` over the LOCAL atoms, ``edge_vec``
        recomputed differentiably from the (normalized) ``coord``/``box``.

    Raises
    ------
    ImportError
        if ``nvalchemi-toolkit-ops`` (CUDA) is not installed.
    """
    require_nv_available(coord.device, "build_neighbor_graph_nv")
    from nvalchemiops.neighbors.neighbor_utils import (
        estimate_max_neighbors,
    )

    device = coord.device
    nf, nloc = atype.shape[:2]
    coord = coord.reshape(nf, nloc, 3)

    if nloc == 0:
        empty_i = torch.zeros((0,), dtype=torch.int64, device=device)
        empty_S = torch.zeros((0, 3), dtype=torch.int64, device=device)
        return neighbor_graph_from_ijs(
            empty_i,
            empty_i,
            empty_S,
            coord,
            box,
            empty_i,
            torch.full((nf,), nloc, dtype=torch.int64, device=device),
            layout=layout,
            with_csr=with_csr,
            canonicalize=canonicalize,
        )

    # Grow the candidate matrix until every neighbor fits. The search and
    # differentiable displacement calculation use the same in-cell images.
    initial_capacity = max(
        64,
        estimate_max_neighbors(float(rcut), atomic_density=0.25),
    )
    # Exclude padded centers and neighbors before the search. Otherwise a
    # single padded frame can widen every row of the candidate matrix.
    atype_flat = torch.as_tensor(atype, device=device).reshape(nf * nloc)
    node_index = torch.nonzero(atype_flat >= 0, as_tuple=False).flatten()
    coord, cell, neighbor_matrix, num_neighbors, shifts = nv_search_matrix(
        coord, box, rcut, start_capacity=initial_capacity, node_index=node_index
    )

    # Decode the dense matrix to a sparse (i, j, S) edge list, lifted back onto
    # the rectangular batch (CPU-testable helper; see nv_matrix_to_ijs).
    center_local, src_local, shift, frame_idx = nv_matrix_to_ijs(
        neighbor_matrix, num_neighbors, shifts, nloc, node_index=node_index
    )

    graph = neighbor_graph_from_ijs(
        center_local,
        src_local,
        shift,
        coord,
        cell,
        frame_idx,
        torch.full((nf,), nloc, dtype=torch.int64, device=device),
        layout=layout,
    )
    # Matrix rows and the real-atom indices used to lift their endpoints
    # both ascend in frame-major order.
    return finalize_neighbor_graph(
        graph,
        nf * nloc,
        atype=atype_flat,
        pair_excl=pair_excl,
        compact=compact,
        with_csr=with_csr,
        canonicalize=canonicalize,
        destination_sorted=True,
    )
