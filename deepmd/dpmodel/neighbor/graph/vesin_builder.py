# SPDX-License-Identifier: LGPL-3.0-or-later
"""Carry-all neighbor graphs from the NumPy interface of Vesin's cell list."""

from typing import (
    TYPE_CHECKING,
)

import numpy as np

from .from_ijs import (
    neighbor_graph_from_ijs,
)
from .graph import (
    GraphLayout,
    NeighborGraph,
    apply_pair_exclusion,
    pad_and_guard_edges,
)
from .host import (
    search_real_atoms,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )


def build_neighbor_graph_vesin(
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None,
    rcut: float,
    layout: GraphLayout | None = None,
    *,
    n_node: np.ndarray | None = None,
    pair_excl: "PairExcludeMask | None" = None,
) -> NeighborGraph:
    """Enumerate every cutoff neighbor on a flat or rectangular node axis.

    Vesin searches on the host without a dense all-pairs distance matrix.
    Its topology passes through the same ``(i, j, S)`` converter as the ASE
    builder, preserving periodic images and the neighbor-minus-center vector
    convention. ``sel`` does not participate in the search.

    Parameters
    ----------
    coord : numpy.ndarray
        Coordinates with shape (N, 3) or (nf, nloc, 3), in Angstrom.
    atype : numpy.ndarray
        Atom types with shape (N,) or (nf, nloc). Negative types are padding.
    box : numpy.ndarray or None
        Periodic cells with shape (nf, 3, 3), in Angstrom; None is nonperiodic.
    rcut : float
        Cutoff radius, in Angstrom.
    layout : GraphLayout or None
        Edge capacity and guard policy.
    n_node : numpy.ndarray or None
        Frame node counts with shape (nf,), required for a flat batch.
    pair_excl : PairExcludeMask or None
        Model-level pair exclusions, applied before edge padding.

    Returns
    -------
    NeighborGraph
        A graph containing all valid directed neighbors within the cutoff.
    """
    from vesin import (
        NeighborList,
    )

    neighbor_list = NeighborList(cutoff=rcut, full_list=True, sorted=True)

    def search(
        positions: np.ndarray, cell: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return neighbor_list.compute(
            np.asarray(positions, dtype=np.float64),
            np.eye(3, dtype=np.float64)
            if cell is None
            else np.asarray(cell, dtype=np.float64),
            periodic=cell is not None,
            quantities="ijS",
        )

    i, j, image, frame_id, counts = search_real_atoms(coord, atype, box, n_node, search)
    graph = neighbor_graph_from_ijs(
        i,
        j,
        image,
        coord,
        box,
        frame_id,
        counts,
        layout=layout if pair_excl is None else GraphLayout(min_edges=0),
    )
    if pair_excl is None:
        return graph
    # The JAX capacity bounds the surviving edges, so host-side exclusion
    # precedes padding to the fixed target.
    graph = apply_pair_exclusion(graph, atype.reshape(-1), pair_excl, compact=True)
    if layout is None:
        layout = GraphLayout()
    graph.edge_index, graph.edge_vec, graph.edge_mask = pad_and_guard_edges(
        graph.edge_index,
        graph.edge_vec,
        layout.edge_capacity,
        layout.edge_guards(atype.size),
    )
    return graph
