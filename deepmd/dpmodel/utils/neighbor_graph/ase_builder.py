# SPDX-License-Identifier: LGPL-3.0-or-later
"""Carry-all NeighborGraph builder backed by ASE's O(N) cell list (optional dep).

``build_neighbor_graph_ase`` is a carry-all search backend: it uses ASE's
``neighbor_list("ijS", ...)`` to enumerate EVERY neighbor within ``rcut`` (no
``sel`` cutoff), then routes the resulting sparse ``(i, j, S)`` edge list through
:func:`neighbor_graph_from_ijs` so ``edge_vec`` is recomputed differentiably from
``coord``/``box`` -- ASE's own distance vectors are intentionally NOT used, to
keep the geometry convention and autograd leaf consistent with every other
builder. ASE is an OPTIONAL dependency, imported lazily inside the function.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from .csr import (
    attach_edge_csr,
)
from .from_ijs import (
    neighbor_graph_from_ijs,
)
from .graph import (
    apply_pair_exclusion,
)
from .host import (
    search_real_atoms,
)

if TYPE_CHECKING:
    import numpy as np

    from deepmd.dpmodel.array_api import (
        Array,
    )

    from .graph import (
        GraphLayout,
        NeighborGraph,
        PairExcludeMask,
    )


def ase_search_ijs(
    positions: np.ndarray, cell: np.ndarray | None, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return directed ASE neighbor pairs and integer lattice shifts."""
    try:
        from ase import (
            Atoms,
        )
        from ase.neighborlist import (
            neighbor_list,
        )
    except ImportError as e:
        raise ImportError(
            "build_neighbor_graph_ase requires the optional 'ase' package; "
            "install ase or use neighbor-graph method 'dense'."
        ) from e

    atoms = Atoms(positions=positions, cell=cell, pbc=cell is not None)
    return neighbor_list("ijS", atoms, rcut)


def build_neighbor_graph_ase(
    coord: Array,
    atype: Array,
    box: Array | None,
    rcut: float,
    layout: GraphLayout | None = None,
    *,
    n_node: Array | None = None,
    with_csr: bool = False,
    canonicalize: bool = False,
    pair_excl: PairExcludeMask | None = None,
    compact: bool = False,
) -> NeighborGraph:
    """Build a CARRY-ALL NeighborGraph using ASE's O(N) cell-list search.

    Per frame, ASE ``neighbor_list("ijS", atoms, rcut)`` returns center ``i``,
    neighbor ``j`` and periodic shift ``S`` such that the neighbor image sits at
    ``positions[j] + S @ cell``. These map directly to the graph convention
    (src=neighbor=j, dst=center=i), and the edge list is fed to
    :func:`neighbor_graph_from_ijs` which recomputes ``edge_vec`` from
    ``coord``/``box`` (ASE's distance vectors are discarded for convention +
    differentiability consistency).

    Parameters
    ----------
    coord
        Rectangular (nf, nloc, 3) or frame-major packed (N, 3) coordinates.
    atype
        (nf, nloc) or packed (N,) local atom types; ``type < 0`` marks a virtual atom, excluded
        as center and neighbor (the search itself is type-blind).
    box
        (nf, 3, 3) simulation cell, or ``None`` for non-periodic.
    rcut
        cutoff radius.
    layout
        edge-axis length policy; ``None`` => dynamic (torch) with ``min_edges`` guards.
    n_node
        For packed coordinates and flat atom types, the number of nodes in each frame.
    with_csr
        Whether to construct destination/source CSR views for a consumer that
        requires edge-grouped reductions.
    canonicalize
        Whether to reorder every edge field into destination-major form. Implies
        ``with_csr=True``.
    pair_excl
        Optional :class:`~deepmd.dpmodel.utils.neighbor_graph.graph.PairExcludeMask`
        for model-level ``pair_exclude_types``. When given,
        :func:`apply_pair_exclusion` is applied after the geometric search. ``None``
        (default) leaves all geometrically valid edges present.
    compact
        Passed to :func:`apply_pair_exclusion`; see that function for details.
        Ignored when ``pair_excl`` is ``None``.

    Returns
    -------
    graph
        The carry-all :class:`NeighborGraph` over the LOCAL atoms
        (one contiguous block per frame), with ``edge_vec`` recomputed
        differentiably from ``coord``/``box``.

    Raises
    ------
    ImportError
        if the optional ``ase`` package is not installed.
    """

    def search(
        positions: np.ndarray, cell: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return ase_search_ijs(positions, cell, rcut)

    i_all, j_all, S_all, nframe_all, counts = search_real_atoms(
        coord, atype, box, n_node, search
    )
    graph = neighbor_graph_from_ijs(
        i_all,
        j_all,
        S_all,
        coord,
        box,
        nframe_all,
        counts,
        layout=layout,
    )
    if pair_excl is not None:
        import array_api_compat

        xp = array_api_compat.array_namespace(coord)
        atype_flat = xp.reshape(xp.asarray(atype), (-1,))
        graph = apply_pair_exclusion(graph, atype_flat, pair_excl, compact=compact)
    if with_csr or canonicalize:
        graph = attach_edge_csr(graph, int(counts.sum()), canonicalize=canonicalize)
    return graph
