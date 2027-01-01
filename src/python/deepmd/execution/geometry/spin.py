# SPDX-License-Identifier: LGPL-3.0-or-later
"""Virtual-site geometry for physical derivatives and PyTorch graph batches."""

from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
)

import array_api_compat
import numpy as np
import torch

from deepmd.atomistic.cell import (
    cell_indices,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
    FrameRequirements,
)
from deepmd.atomistic.neighbors import (
    ImageEdges,
)
from deepmd.atomistic.quantities import (
    QuantitySpec,
)
from deepmd.dpmodel.composition.models.deep_spin import (
    SpinModelBase,
)
from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    compact_nodes,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    SiteIndex,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    build_site_graph as rank_site_graph,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    site_selection,
    virtual_site_types,
)
from deepmd.execution.compile.fx import (
    stop_gradient,
)
from deepmd.execution.geometry.batch import (
    SiteBatchGraph,
    pad_frames,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.response.edges import (
    bind_edge_geometry,
)
from deepmd.execution.search.method import (
    allow_cell_bins,
)
from deepmd.tensors.array_api import (
    Array,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.composition.evaluation.model import (
        BaseModel,
    )


def distance_inputs(model: "BaseModel") -> FrameRequirements:
    """Select only the columns needed to locate the descriptor's sites."""
    if isinstance(model, SpinModelBase):
        return FrameRequirements(
            conditions={"spin": QuantitySpec(("atom", "xyz"), "μB")}
        )
    return FrameRequirements()


def tabulation_sites(
    model: "BaseModel", frames: AtomicFrames
) -> tuple[np.ndarray, np.ndarray]:
    """Expand active virtual sites and mask placeholders for distance statistics."""
    positions = frames.positions
    types = frames.atom_types
    if isinstance(model, SpinModelBase):
        spin = frames.conditions["spin"]
        if spin is None or (
            spin.frame_present is not None and not spin.frame_present.all()
        ):
            raise ValueError(
                "DeepSpin tabulation requires spin for every selected frame"
            )
        active = (types >= 0) & model.spin.get_use_spin()[types]
        if spin.row_present is not None and np.any(active & ~spin.row_present):
            raise ValueError("Missing spin on a magnetic site for DeepSpin tabulation")
        offsets = model.virtual_displacement(
            spin.values, types, model.spin.get_virtual_scale_mask()
        )
        virtual = virtual_site_types(types, model.ntypes_real)
        types = np.concatenate((types, np.where(active, virtual, -1)), axis=1)
        positions = np.concatenate((positions, positions + offsets), axis=1)
    return positions, types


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
def expand_spin_graph(
    model: SpinModelBase,
    coord: Array,
    atype: Array,
    spin: Array,
    n_node: Array,
    n_local: Array | None,
    edge_index: Array,
    edge_mask: Array,
    *,
    mapping: Array | None = None,
) -> tuple[NeighborGraph, Array]:
    """Expand a physical candidate graph into ranked pairs of displaced sites.

    Each unmasked edge names one physical image, excluding only the center's
    own image. The input must cover the cutoff plus twice the maximum spin
    displacement. Coordinates, types and spins include explicit ghosts,
    with physical counts per frame. The owner and its virtual partner
    share the same periodic translation.

    For a periodic system whose images all have local owners, ``mapping``
    maps extended physical rows to the flat owned atom axis. A partition
    with remote ghosts keeps those rows and omits the mapping.
    """
    xp = array_api_compat.array_namespace(coord)
    src, dst = edge_index
    valid = edge_mask & (src != dst)
    src, dst = src[valid], dst[valid]
    precision = model.atomic_model.ranked_edge_precision()
    return rank_site_graph(
        coord,
        atype,
        model.virtual_displacement(spin, atype, model.virtual_scale_mask),
        model.ntypes_real,
        n_node,
        n_local,
        rcut=model.get_rcut(),
        limit=model.atomic_model.get_nsel(),
        pair_excl=model.atomic_model.pair_excl,
        coord_dtype=coord.dtype,
        edge_dtype=get_xp_precision(xp, precision) if precision is not None else None,
        candidates=ImageEdges(coord, dst, src, coord[src]),
        mapping=mapping,
    )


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
    precision = atomic.ranked_edge_precision()
    graph, types = rank_site_graph(
        coord,
        atype,
        offset,
        model.ntypes_real,
        rcut=atomic.get_rcut(),
        limit=atomic.get_nsel(),
        pair_excl=atomic.pair_excl,
        coord_dtype=coord.dtype,
        edge_dtype=get_xp_precision(torch, precision)
        if precision is not None
        else None,
        box=box,
        allow_bins=allow_cell_bins(method),
    )
    if with_csr:
        graph = attach_edge_csr(
            graph,
            types.numel(),
            destination_sorted=True,
            presorted=atomic.pair_excl is None,
        )
    if box is not None and atomic.uses_multihop_geometry():
        wrap_site_centers(graph, box)
    if n_node is not None:
        graph, keep = compact_nodes(graph, types >= 0)
        return SiteBatchGraph(graph, types[keep], None)
    physical = torch.arange(atype.numel(), device=atype.device, dtype=torch.int64)
    return SiteBatchGraph(graph, types, physical)
