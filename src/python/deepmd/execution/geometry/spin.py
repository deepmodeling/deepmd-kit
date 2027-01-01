# SPDX-License-Identifier: LGPL-3.0-or-later
"""Virtual-site geometry for physical derivatives and PyTorch graph batches."""

from dataclasses import (
    replace,
)

import torch

from deepmd.dpmodel.model.spin_graph import build_spin_graph as expand_spin_graph
from deepmd.dpmodel.model.spin_model import (
    SpinModelBase,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    compact_nodes,
)
from deepmd.dpmodel.neighbor.region import (
    cell_indices,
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
from deepmd.execution.neighbor.graph_builder import (
    pad_frames,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.fx import (
    stop_gradient,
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
    image = cell_indices(virtual, cells)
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


def build_site_batch(
    model: SpinModelBase,
    coord: torch.Tensor,
    atype: torch.Tensor,
    spin: torch.Tensor,
    box: torch.Tensor | None,
    n_node: torch.Tensor | None,
    *,
    method: str = "auto",
    with_csr: bool = False,
) -> SiteBatchGraph:
    """Rank both sites in complete frames and retain physical row identities.

    Spin offsets determine the selected images. Their variation enters the
    response exactly once on the physical atom axis in project_site_geometry.
    """
    spin = spin.reshape(*atype.shape, 3)
    if n_node is not None:
        coord, atype, spin = pad_frames(coord, atype, n_node, spin)
    offset = model.virtual_displacement(spin.detach(), atype, model.virtual_scale_mask)
    atomic = model.atomic_model
    graph, types = rank_site_graph(
        coord,
        atype,
        offset,
        model.ntypes_real,
        rcut=atomic.get_rcut(),
        limit=atomic.get_nsel(),
        pair_excl=atomic.pair_excl,
        coord_dtype=env.GLOBAL_PT_FLOAT_PRECISION,
        edge_dtype=env.PRECISION_DICT.get(atomic.ranked_edge_precision()),
        box=box,
        method=method,
        with_csr=with_csr,
    )
    if box is not None and atomic.uses_multihop_geometry():
        wrap_site_centers(graph, box)
    if n_node is not None:
        graph, keep = compact_nodes(graph, types >= 0)
        return SiteBatchGraph(graph, types[keep], None)
    physical = torch.arange(atype.numel(), device=atype.device, dtype=torch.int64)
    return SiteBatchGraph(graph, types, physical)
