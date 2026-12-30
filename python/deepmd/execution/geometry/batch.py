# SPDX-License-Identifier: LGPL-3.0-or-later
"""Batch geometry shared by eager and compiled model forwards."""

from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np
import torch

from deepmd.dpmodel.atomic_model.geometry import (
    build_ranked_graph,
    restore_model_output,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_bounded_graph,
    compact_nodes,
    pack_molecules,
    prepare_grid,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    ordered_edge_view,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.output_def import (
    OutputVariableDef,
)
from deepmd.execution.neighbor import (
    graph_builder,
)
from deepmd.execution.neighbor.ranked import build_ranked_graph as device_ranked_graph

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )


def check_owned_frames(
    n_node: torch.Tensor,
    n_local: torch.Tensor | None,
    communicator: torch.Tensor | None = None,
    periodic_marks: torch.Tensor | None = None,
) -> None:
    """Reject halo nodes in the non-periodic frames of a single domain with a long-range module.

    The module sums over every pair of atoms of a non-periodic frame, so a
    frame that one domain holds whole owns all its nodes; halo nodes would
    carry no charge and remove their interactions from the sum. Across the
    domains of a communicator, every domain owns its share of the frame
    instead. The halo nodes of a periodic frame are images of its atoms,
    which carry no charge: the reciprocal-space sum holds the images itself.
    The counts are read eagerly only: a traced lower receives them from
    callers that check them.

    Parameters
    ----------
    n_node
        Per-frame node counts with shape ``(nf,)``.
    n_local
        Per-frame owned node counts with shape ``(nf,)``, or ``None``.
    communicator
        The communicator input of the compact lower, a CPU tensor holding the
        address of an MPI_Comm handle or zero, or ``None`` for a single domain.
    periodic_marks
        A tensor with a nonzero entry when the frames are periodic, such as
        their cells or the frame mask of a reciprocal-space topology, or
        ``None`` for non-periodic frames. It is read only after the fake
        check, so that a traced lower computes nothing on it.

    Raises
    ------
    ValueError
        If a non-periodic frame of a single domain carries halo nodes.
    """
    from torch._subclasses.fake_tensor import (
        is_fake,
    )

    if n_local is None or n_local is n_node or is_fake(n_local):
        return
    if communicator is not None and int(communicator.reshape(-1)[0]) != 0:
        return
    if periodic_marks is not None and bool(torch.any(periodic_marks != 0)):
        return
    if not torch.equal(n_local, n_node):
        raise ValueError(
            "a model with a long-range module evaluates complete non-periodic "
            "frames on a single domain, whose graph owns every node (n_local "
            f"== n_node), but got n_local {n_local.tolist()} for n_node "
            f"{n_node.tolist()}"
        )


def _select_nodes(value: torch.Tensor, index: torch.Tensor | None) -> torch.Tensor:
    # Compaction preserves input order. Equal lengths imply the identity
    # without reading the index values back from the device.
    if index is None or index.numel() == value.shape[0]:
        return value
    return value.index_select(0, index)


class BatchGraph(NamedTuple):
    """A neighbor graph, its flat types and the map back to padded indices."""

    graph: NeighborGraph
    atype: torch.Tensor
    node_index: torch.Tensor | None

    @property
    def counts(self) -> torch.Tensor:
        """Number of output rows per frame before rectangular restoration."""
        return self.graph.n_node

    @classmethod
    def from_rectangular(
        cls, graph: NeighborGraph, atype: torch.Tensor
    ) -> "BatchGraph":
        """Compact padded frames once for all geometry and per-atom fields."""
        flat = atype.reshape(-1)
        compact, index = compact_nodes(graph, flat >= 0)
        return cls(compact, _select_nodes(flat, index), index)

    def requires_rebuild(
        self,
        coord: torch.Tensor,
        box: torch.Tensor | None,
        grid: torch.Tensor | None,
    ) -> bool:
        """Only independent edge leaves can reuse detached geometry during AD."""
        if self.graph.selection is None and self.graph.coord is None:
            return False
        return (
            coord.requires_grad
            or (box is not None and box.requires_grad)
            or (grid is not None and grid.requires_grad)
        )

    def for_evaluation(self) -> "BatchGraph":
        """Preserve neighbor ranks when a producer emits unordered center blocks."""
        graph = self.graph
        if graph.selection is None or graph.destination_sorted:
            return self
        order = torch.argsort(graph.edge_index[1], stable=True)
        return self._replace(graph=ordered_edge_view(graph, order))

    def bind_molecular_edges(
        self, graph: NeighborGraph, atype: torch.Tensor
    ) -> "BatchGraph":
        """Align selected edges with the packed atoms of complete molecules.

        A rectangular search includes the padding rows on its node axis.
        The molecular token axis still spans the original sequence width.
        """
        if self.atype.numel() != atype.numel():
            graph, _ = compact_nodes(graph, atype.reshape(-1) >= 0)
        graph = replace(graph, coord=self.graph.coord, token_mask=self.graph.token_mask)
        return self._replace(graph=graph)

    def nodes(self, value: torch.Tensor) -> torch.Tensor:
        """Select physical rows from a field with a flat leading node axis."""
        return _select_nodes(value, self.node_index)

    def restore(
        self,
        result: dict[str, torch.Tensor],
        fields: dict[str, OutputVariableDef],
        width: int,
        *,
        extra_nodes: tuple[str, ...] = (),
        grid: torch.Tensor | np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        """Restore rectangular output columns or retain the packed frame counts."""
        if self.node_index is None:
            result["n_node"] = self.counts
            return result
        return restore_model_output(
            result,
            fields,
            self.node_index,
            self.graph.n_node.shape[0],
            width,
            extra_nodes=extra_nodes,
            grid=grid,
        )

    def topologies(
        self, atomic: torch.nn.Module, coord: torch.Tensor, box: torch.Tensor | None
    ) -> dict[str, "Topology"]:
        """Build any additional neighborhoods on the same compact node axis."""
        if not atomic.required_topologies():
            return {}
        positions = self.nodes(coord.detach().reshape(-1, 3))
        return atomic.build_topologies(
            positions,
            self.graph.n_node,
            None if box is None else box.reshape(self.graph.n_node.shape[0], 9),
            atype=self.atype,
        )


class SiteBatchGraph(BatchGraph):
    """A graph with a pair of sites for every physical output row."""

    __slots__ = ()

    @property
    def counts(self) -> torch.Tensor:
        return self.graph.n_node // 2


def _ranked_batch(
    graph: NeighborGraph, atype: torch.Tensor, n_node: torch.Tensor | None
) -> BatchGraph:
    types = atype.reshape(-1)
    if n_node is not None:
        graph, index = compact_nodes(graph, types >= 0)
        return BatchGraph(graph, _select_nodes(types, index), None)
    # Vacant mixed slots can read the first type in the original frame.
    index = torch.arange(types.shape[0], dtype=torch.int64, device=atype.device)
    return BatchGraph(graph, types, index)


def build_bounded_batch(
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    limit: int,
    *,
    pair_excl: PairExcludeMask | None,
    edge_dtype: torch.dtype | None,
    grid: torch.Tensor,
    query_type: int,
) -> BatchGraph:
    """Build query rows from the selection recorded in a deployment program."""
    n_sources = atype.shape[1]
    coord, atype = prepare_grid(coord, atype, grid, query_type)
    graph = build_bounded_graph(
        coord,
        atype,
        box,
        rcut,
        limit,
        edge_dtype=edge_dtype,
        pair_excl=pair_excl,
        n_sources=n_sources,
    )
    return _ranked_batch(graph, atype, None)


def build_batch_graph(
    model: torch.nn.Module,
    method: str | None,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    n_node: torch.Tensor | None,
    *,
    neighbor_list: NeighborList | None = None,
    spin: torch.Tensor | None = None,
    grid: torch.Tensor | None = None,
    with_csr: bool = False,
) -> BatchGraph:
    """Build the discrete neighborhood before the lower creates its geometry leaves."""
    atomic = model.atomic_model
    if grid is not None:
        if not model.has_grid():
            raise ValueError("The model does not accept grid queries.")
        if any(value is not None for value in (n_node, spin, neighbor_list)):
            raise ValueError(
                "Grid queries require rectangular frames without spin or an external neighbor list."
            )
    # An explicit provider supplies selected rows even when the model
    # ordinarily evaluates every neighbor inside the cutoff.
    if neighbor_list is not None:
        atomic.check_bounded_neighbors()
    elif not model_uses_bounded_neighbors(model):
        return _build_full_batch_graph(
            model,
            "dense" if method is None else method,
            coord,
            atype,
            box,
            n_node,
            with_csr=with_csr,
        )
    if method is None:
        method = "auto"
    if model.has_grid() and grid is None:
        raise ValueError("The model requires grid coordinates for prediction.")
    molecule = None
    if atomic.requires_complete_frames():
        if spin is not None:
            raise ValueError("Molecular frames do not support spin.")
        molecule = BatchGraph(
            *pack_molecules(
                coord,
                atype,
                box,
                n_node,
                min_frame_size=atomic.min_frame_size(),
                max_frame_size=atomic.max_frame_size(),
            )
        )
        if not atomic.uses_neighbor_slots:
            return molecule
        box = None
    if spin is not None and hasattr(type(model), "build_site_graph"):
        return model.build_site_graph(
            coord, atype, spin, box, n_node, method=method, with_csr=with_csr
        )
    n_sources = None
    if n_node is not None:
        coord, atype = graph_builder.pad_frames(coord, atype, n_node)
    elif grid is not None:
        n_sources = atype.shape[1]
        coord, atype = prepare_grid(coord, atype, grid, atomic.get_ntypes() - 1)
    graph = build_ranked_graph(
        atomic,
        coord,
        atype,
        box,
        neighbor_list=neighbor_list,
        n_sources=n_sources,
        method=method,
        with_csr=with_csr,
        external_search=device_ranked_graph,
    )
    if molecule is not None:
        return molecule.bind_molecular_edges(graph, atype)
    return _ranked_batch(graph, atype, n_node)


@torch.no_grad()
def _build_full_batch_graph(
    model: torch.nn.Module,
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    n_node: torch.Tensor | None,
    *,
    with_csr: bool,
) -> BatchGraph:
    """Search on physical nodes before the full graph creates its edge leaves."""
    pair_excl = model.atomic_model.pair_excl
    rcut = model.get_rcut()
    if n_node is not None:
        graph = graph_builder.build_ragged_neighbor_graph(
            method, coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
        )
        return BatchGraph(graph, atype, None)

    if method == "nv":
        from deepmd.execution.neighbor import (
            ragged_nv_graph,
        )

        if ragged_nv_graph.supports_flat_nv_search(coord, atype, box, rcut):
            # Search on the physical axis. The same frame-major index restores
            # rectangular outputs and identifies Cartesian Hessian directions.
            mask = atype >= 0
            index = torch.nonzero(mask.reshape(-1)).flatten()
            types = _select_nodes(atype.reshape(-1), index)
            if len(atype) == 1 and index.numel():
                graph = ragged_nv_graph.build_single_frame_graph_nv(
                    coord, types, index, box, rcut, pair_excl, with_csr=with_csr
                )
            else:
                graph = ragged_nv_graph.try_build_flat_neighbor_graph_nv(
                    _select_nodes(coord.reshape(atype.numel(), 3), index),
                    types,
                    mask.sum(dim=1),
                    box,
                    rcut,
                    pair_excl,
                    with_csr=with_csr,
                )
            if graph is not None:
                return BatchGraph(graph, types, index)

    graph = graph_builder.build_neighbor_graph_for_method(
        method, coord, atype, box, rcut, pair_excl, with_csr=with_csr
    )
    return BatchGraph.from_rectangular(graph, atype)
