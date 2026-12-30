# SPDX-License-Identifier: LGPL-3.0-or-later
"""Batch geometry shared by eager and compiled model forwards."""

from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from dataclasses import (
    replace,
)
from typing import (
    Any,
    NamedTuple,
)

import numpy as np
import torch

from deepmd.dpmodel.model.base_model import (
    graph_model,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.make_model import (
    restore_model_output,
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
from deepmd.pt_expt.neighbor import (
    graph_builder,
)
from deepmd.pt_expt.runtime import (
    env,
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
    ) -> dict[str, Any]:
        """Build any additional neighborhoods on the same compact node axis."""
        if not atomic.required_topologies():
            return {}
        positions = self.nodes(coord.detach().reshape(-1, 3))
        return atomic.build_topologies(
            positions,
            self.graph.n_node,
            box,
            atype=self.atype,
            pair_excl=atomic.pair_excl,
        )


class SiteBatchGraph(BatchGraph):
    """A graph with a pair of sites for every physical output row."""

    __slots__ = ()

    @property
    def counts(self) -> torch.Tensor:
        return self.graph.n_node // 2


# Restrict a prepared batch to the calling thread and model. It never becomes
# module state, a DDP buffer, or part of the traced graph-lower interface.
_prepared: ContextVar[tuple[torch.nn.Module, BatchGraph | None] | None] = ContextVar(
    "prepared_batch_graph", default=None
)


@contextmanager
def use_batch_graph(model: torch.nn.Module, batch: BatchGraph | None) -> Iterator[None]:
    """Provide a prebuilt graph for the current forward pass."""
    if batch is not None:
        graph = batch.graph
        if graph.selection is not None and not graph.destination_sorted:
            order = torch.argsort(graph.edge_index[1], stable=True)
            batch = batch._replace(graph=ordered_edge_view(graph, order))
    token = _prepared.set((graph_model(model), batch))
    try:
        yield
    finally:
        _prepared.reset(token)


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
    grid: torch.Tensor | None = None,
    query_type: int | None = None,
    method: str = "auto",
    with_csr: bool = False,
    preserve_holes: bool = False,
    n_node: torch.Tensor | None = None,
) -> BatchGraph:
    """Select neighbors of atoms and optional query points from physical atoms."""
    n_sources = None
    if grid is not None:
        if query_type is None:
            raise ValueError("Grid queries require a reserved center type.")
        n_sources = atype.shape[1]
        coord, atype = prepare_grid(coord, atype, grid, query_type)
    graph = build_bounded_graph(
        coord,
        atype,
        box,
        rcut,
        limit,
        edge_dtype=edge_dtype,
        method=method,
        pair_excl=pair_excl,
        with_csr=with_csr,
        preserve_holes=preserve_holes,
        n_sources=n_sources,
    )
    return _ranked_batch(graph, atype, n_node)


def build_ranked_batch_graph(
    atomic: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    n_node: torch.Tensor | None = None,
    *,
    edge_dtype: torch.dtype | None,
    method: str = "auto",
    with_csr: bool = False,
    preserve_holes: bool = False,
    neighbor_list: NeighborList | None = None,
    grid: torch.Tensor | None = None,
) -> BatchGraph:
    """Construct the mixed selection once for all consumers of an atomic model."""
    if n_node is not None:
        coord, atype = graph_builder.pad_frames(coord, atype, n_node)
    if neighbor_list is None:
        return build_bounded_batch(
            coord,
            atype,
            box,
            atomic.get_rcut(),
            atomic.get_nsel(),
            grid=grid,
            query_type=atomic.get_ntypes() - 1 if grid is not None else None,
            n_node=n_node,
            edge_dtype=edge_dtype,
            method=method,
            pair_excl=atomic.pair_excl,
            with_csr=with_csr,
            preserve_holes=preserve_holes,
        )

    from deepmd.pt_expt.neighbor.ranked import (
        build_ranked_graph,
    )

    graph = build_ranked_graph(
        coord,
        atype,
        box,
        atomic.get_rcut(),
        atomic.get_sel(),
        mixed_types=atomic.mixed_types(),
        pair_excl=atomic.pair_excl,
        edge_dtype=edge_dtype,
        coord_dtype=coord.dtype,
        sort_neighbors=atomic.need_sorted_nlist_for_lower(),
        neighbor_list=neighbor_list,
    )
    return _ranked_batch(graph, atype, n_node)


def molecular_batch(
    atomic: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    n_node: torch.Tensor | None = None,
    *,
    preserve_holes: bool = False,
    method: str = "auto",
    neighbor_list: NeighborList | None = None,
) -> BatchGraph:
    """Pack each molecule and search only if another component needs local edges."""
    batch = BatchGraph(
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
        return batch
    edges = build_ranked_batch_graph(
        atomic,
        coord,
        atype,
        None,
        n_node,
        preserve_holes=preserve_holes,
        edge_dtype=env.PRECISION_DICT.get(atomic.ranked_edge_precision()),
        method=method,
        neighbor_list=neighbor_list,
    ).graph
    return batch.bind_molecular_edges(edges, atype)


def build_batch_graph(
    model: torch.nn.Module,
    method: str,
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
    model = graph_model(model)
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
            model, method, coord, atype, box, n_node, with_csr=with_csr
        )
    if model.has_grid() and grid is None:
        raise ValueError("The model requires grid coordinates for prediction.")
    if atomic.requires_complete_frames():
        if spin is not None:
            raise ValueError("Molecular frames do not support spin.")
        return molecular_batch(
            atomic,
            coord,
            atype,
            box,
            n_node,
            method=method,
            neighbor_list=neighbor_list,
        )
    if spin is not None and hasattr(type(model), "build_site_graph"):
        return model.build_site_graph(
            coord, atype, spin, box, n_node, method=method, with_csr=with_csr
        )
    return build_ranked_batch_graph(
        atomic,
        coord,
        atype,
        box,
        n_node,
        edge_dtype=env.PRECISION_DICT.get(atomic.ranked_edge_precision()),
        method=method,
        with_csr=with_csr,
        neighbor_list=neighbor_list,
        grid=grid,
    )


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
        from deepmd.pt_expt.neighbor import (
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


def forward_batch_graph(
    model: torch.nn.Module,
    method: str,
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
    """Return the current forward's geometry and observe its contacts once."""
    model = graph_model(model)
    prepared = _prepared.get()
    batch = prepared[1] if prepared is not None and prepared[0] is model else None
    # Complete neighborhoods differentiate independent edge leaves. Selected
    # edges and molecular coordinates can carry an outer potential's gradients.
    if (
        batch is None
        or neighbor_list is not None
        or (
            (
                coord.requires_grad
                or (box is not None and box.requires_grad)
                or (grid is not None and grid.requires_grad)
            )
            and (batch.graph.selection is not None or batch.graph.coord is not None)
        )
    ):
        batch = build_batch_graph(
            model,
            method,
            coord,
            atype,
            box,
            n_node,
            spin=spin,
            grid=grid,
            neighbor_list=neighbor_list,
            with_csr=with_csr,
        )
    model.observe_contacts(batch.graph, batch.atype)
    return batch
