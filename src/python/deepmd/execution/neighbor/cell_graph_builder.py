# SPDX-License-Identifier: LGPL-3.0-or-later
"""Carry-all NeighborGraph builder backed by the native CPU cell list.

The threaded search emits ascending centers. The differentiable builder
reconstructs the displacement of each pair from its image shift. The fused
inference operator returns detached geometry and both CSR views directly.
"""

from __future__ import (
    annotations,
)

from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.neighbor.graph import (
    GraphLayout,
    NeighborGraph,
)
from deepmd.execution.neighbor.edge_list import (
    build_neighbor_graph_from_frames,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )


@cache
def is_cell_search_available() -> bool:
    """Check the two CPU implementations registered by the cell-list library."""
    from deepmd.execution.runtime.cxx_op import (
        has_op,
    )

    return has_op("neighbor_search", "cpu", allow_composite=False) and has_op(
        "neighbor_graph", "cpu", allow_composite=False
    )


def require_cell_search() -> None:
    """Require the threaded CPU search for a forced cell-list request."""
    if not is_cell_search_available():
        raise ImportError(
            "build_neighbor_graph_cell requires the DeePMD-kit PyTorch "
            "operator library; use neighbor_graph_method='dense'."
        )


def build_neighbor_graph_fused(
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    edge_dtype: torch.dtype = torch.float64,
) -> NeighborGraph:
    """Build a single-frame destination-major graph entirely in the operator.

    The search already computes every displacement it tests, so handing them
    back removes the gathers that would recompute them, the sort that would
    group the payload, and the reordering of every edge field. What remains is
    the search itself and one pass for the source permutation.

    The displacements are therefore *not* a differentiable function of
    ``coord``. This builder serves a frozen artifact, whose forces come from
    the model's own analytical backward with the displacements as inputs; a
    caller that differentiates through the graph must use
    :func:`build_neighbor_graph_cell`.

    Parameters
    ----------
    coord : torch.Tensor
        Coordinates with shape ``(nloc, 3)``.
    atype : torch.Tensor
        Atom types with shape ``(nloc,)``. Virtual atoms are rejected because
        the fused path has no filtering stage.
    box : torch.Tensor or None
        Lattice matrix with shape ``(3, 3)``, or ``None`` when the system is
        not periodic.
    rcut : float
        Cutoff radius.
    edge_dtype : torch.dtype
        Scalar type of the returned displacements.

    Returns
    -------
    NeighborGraph
        A destination-major graph with both CSR views attached.

    Raises
    ------
    ValueError
        If any atom is virtual.
    """
    require_cell_search()
    if bool((atype < 0).any()):
        raise ValueError(
            "the fused graph builder has no virtual-atom filter; use "
            "build_neighbor_graph_cell for a system carrying atype < 0"
        )
    empty_cell = torch.zeros((3, 3), dtype=coord.dtype, device=coord.device)
    (
        edge_index,
        edge_vec,
        edge_mask,
        destination_row_ptr,
        source_order,
        source_row_ptr,
    ) = torch.ops.deepmd.neighbor_graph(
        coord.detach(),
        box.detach() if box is not None else empty_cell,
        box is not None,
        float(rcut),
        edge_dtype,
    )
    return NeighborGraph(
        n_node=torch.full((1,), coord.shape[0], dtype=torch.int64, device=coord.device),
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
        destination_order=torch.arange(
            edge_index.shape[1], dtype=torch.int64, device=coord.device
        ),
        destination_row_ptr=destination_row_ptr,
        source_order=source_order,
        source_row_ptr=source_row_ptr,
        destination_sorted=True,
    )


def cell_search_ijs(
    positions: torch.Tensor,
    cell: torch.Tensor | None,
    periodic: bool,
    rcut: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the native cell-list search for one frame.

    Parameters
    ----------
    positions : torch.Tensor
        Detached coordinates with shape ``(nloc, 3)``.
    cell : torch.Tensor or None
        Lattice matrix with shape ``(3, 3)``, rows being the lattice vectors.
        Ignored when the system is not periodic.
    periodic : bool
        Whether the lattice wraps.
    rcut : float
        Cutoff radius.

    Returns
    -------
    ii : torch.Tensor
        Center index of each pair with shape ``(E,)``, ascending.
    jj : torch.Tensor
        Neighbor index of each pair with shape ``(E,)``.
    ss : torch.Tensor
        Integer lattice image of each pair with shape ``(E, 3)``.
    """
    empty_cell = torch.zeros((3, 3), dtype=positions.dtype, device=positions.device)
    return torch.ops.deepmd.neighbor_search(
        positions,
        cell if periodic else empty_cell,
        periodic,
        float(rcut),
    )


def build_neighbor_graph_cell(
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
) -> NeighborGraph:
    """Build a carry-all NeighborGraph with the native CPU cell list.

    Emits the same neighbor set as every other builder; the choice is
    performance-only. Frames are searched one at a time, which is what the
    single-frame inference call this builder serves needs.

    Parameters
    ----------
    coord : torch.Tensor
        Coordinates with shape (nf, nloc, 3) or (nf, nloc * 3).
    atype : torch.Tensor
        Atom types with shape ``(nf, nloc)``.
    box : torch.Tensor or None
        Simulation cells with shape ``(nf, 3, 3)``, or ``None`` when the system
        is not periodic.
    rcut : float
        Cutoff radius.
    layout : GraphLayout or None
        Edge-axis length policy.
    with_csr : bool
        Whether to construct destination and source CSR views.
    canonicalize : bool
        Whether to reorder every edge field into destination-major form.
        Implies ``with_csr``.
    pair_excl : PairExcludeMask or None
        Model-level ``pair_exclude_types`` mask, applied after the geometric
        search.
    compact : bool
        Passed to :func:`apply_pair_exclusion`.

    Returns
    -------
    NeighborGraph
        The carry-all graph over the local atoms.

    Raises
    ------
    ImportError
        If the native search is not registered for this build.
    """
    require_cell_search()

    def search(
        _frame: int, positions: torch.Tensor, cell: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return cell_search_ijs(
            positions.detach(),
            cell.detach() if cell is not None else None,
            cell is not None,
            rcut,
        )

    return build_neighbor_graph_from_frames(
        coord,
        atype,
        box,
        layout,
        search,
        destination_sorted=True,
        pair_excl=pair_excl,
        compact=compact,
        with_csr=with_csr,
        canonicalize=canonicalize,
    )
