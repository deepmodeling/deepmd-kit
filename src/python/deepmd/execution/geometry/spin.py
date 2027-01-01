# SPDX-License-Identifier: LGPL-3.0-or-later
"""Virtual-site geometry for physical derivatives and PyTorch graph batches."""

from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.model.spin_graph import build_spin_graph as expand_spin_graph
from deepmd.dpmodel.model.spin_model import (
    SpinModelBase,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
)
from deepmd.dpmodel.neighbor.region import (
    cell_indices,
    inverse_cell,
)
from deepmd.dpmodel.neighbor.spin import (
    SiteIndex,
)
from deepmd.dpmodel.neighbor.spin import build_site_graph as rank_site_graph
from deepmd.dpmodel.neighbor.spin import (
    site_selection,
)
from deepmd.execution.geometry.batch import (
    SiteBatchGraph,
)
from deepmd.execution.geometry.derivatives import (
    bind_edge_geometry,
)
from deepmd.execution.runtime.fx import (
    stop_gradient,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExclusions,
    )


def wrap_site_centers(graph: NeighborGraph, box: torch.Tensor) -> None:
    """Place the centers of the site-based virial in the primary cell.

    The multihop backbone partitions the virial at individually wrapped
    centers. Translate both endpoints of each selected pair together.
    The edge vector and the fixed-spin strain displacement are invariant.
    """
    selection = graph.selection
    assert selection is not None
    centers = selection.centers
    cells = box.reshape(-1, 3, 3).to(centers)
    virtual = centers.reshape(cells.shape[0], 2, -1, 3)[:, 1]
    image = cell_indices(virtual, inverse_cell(cells))
    delta = torch.cat((torch.zeros_like(virtual), image @ cells), dim=1).reshape(-1, 3)
    sources = selection.sources
    if sources is not None:
        sources = sources - delta[graph.edge_index[1]]
    graph.selection = replace(selection, centers=centers - delta, sources=sources)


def project_site_geometry(
    sites: NeighborGraph,
    index: SiteIndex,
    offset: torch.Tensor,
    *,
    cartesian: bool,
    magnetic: bool,
    multihop_virial: bool,
) -> tuple[NeighborGraph, torch.Tensor | None]:
    """Bind site displacements to Cartesian and spin variations of their owners.

    For a site pair, v = R_src - R_dst + d_src - d_dst, where d is zero
    at a real site and the spin offset at its virtual partner. Each physical
    image retains its translation under strain. The site input carries
    physical image vectors in selection.displacements. A mixed-precision
    descriptor uses the unrounded site endpoints for its own cutoffs.
    """
    selection = sites.selection
    assert selection is not None
    src, dst = sites.edge_index
    leaf = sites.edge_vec
    if cartesian and not leaf.requires_grad:
        leaf = stop_gradient(leaf).requires_grad_(True)
    vectors = leaf
    delta = torch.where(index.is_virtual[:, None], offset[index.owner], 0.0)
    if magnetic:
        # Add only the variation so the selected vectors keep their rounded
        # endpoint values even when positions and spins differ in precision.
        change = delta - stop_gradient(delta)
        vectors = leaf + (change[src] - change[dst]).to(leaf.dtype)
    physical = index.physical_graph(sites)
    physical.edge_vec = leaf
    sites.selection = site_selection(sites)
    bind_edge_geometry(sites, vectors)

    shift = stop_gradient(delta).to(selection.centers.dtype)
    # Independent periodic wrapping can place a virtual center in a
    # different cell from the real site carrying its owner's energy.
    edge_centers = selection.centers[dst] - shift[dst] if multihop_virial else None
    return physical, edge_centers


@torch.no_grad()
def build_spin_graph(
    model: SpinModelBase,
    coord: torch.Tensor,
    atype: torch.Tensor,
    spin: torch.Tensor,
    n_node: torch.Tensor,
    n_local: torch.Tensor | None,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    *,
    mapping: torch.Tensor | None = None,
) -> SiteBatchGraph:
    """Prepare a ranked batch from explicit physical neighbors and halo rows."""
    graph, types = expand_spin_graph(
        model,
        coord,
        atype,
        spin,
        n_node,
        n_local,
        edge_index,
        edge_mask,
        mapping=mapping,
    )
    return SiteBatchGraph(graph, types, None)


def build_site_graph(
    coord: torch.Tensor,
    atype: torch.Tensor,
    spin: torch.Tensor,
    box: torch.Tensor | None,
    *,
    virtual_scale: torch.Tensor,
    wrap_centers: bool,
    rcut: float,
    limit: int,
    pair_excl: "PairExclusions | None",
    coord_dtype: torch.dtype,
    edge_dtype: torch.dtype | None,
    candidates: ImageEdges | None = None,
    method: str = "auto",
    with_csr: bool = False,
) -> SiteBatchGraph:
    """Select both sites of each atom on complete rectangular frames.

    Coordinates and spins have shape (F, N, 3). Both sites share the
    translation of their physical owner. An external search supplies the
    physical images with their lattice ranks.
    """
    offset = SpinModelBase.virtual_displacement(spin.detach(), atype, virtual_scale)
    graph, types = rank_site_graph(
        coord,
        atype,
        offset,
        virtual_scale.shape[0],
        rcut=rcut,
        limit=limit,
        pair_excl=pair_excl,
        coord_dtype=coord_dtype,
        edge_dtype=edge_dtype,
        candidates=candidates,
        box=box,
        method=method,
        with_csr=with_csr,
    )
    if wrap_centers and box is not None:
        wrap_site_centers(graph, box)
    physical = torch.arange(atype.numel(), device=atype.device, dtype=torch.int64)
    return SiteBatchGraph(graph, types, physical)
