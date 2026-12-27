# SPDX-License-Identifier: LGPL-3.0-or-later
"""Carry-all batch geometry shared by eager and compiled model forwards."""

from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from typing import (
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    compact_nodes,
    expand_node_values,
)
from deepmd.dpmodel.output_def import (
    OutputVariableDef,
)
from deepmd.pt_expt.neighbor import (
    graph_builder,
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

    @classmethod
    def from_rectangular(
        cls, graph: NeighborGraph, atype: torch.Tensor
    ) -> "BatchGraph":
        """Compact padded frames once for all geometry and per-atom fields."""
        flat = atype.reshape(-1)
        compact, index = compact_nodes(graph, flat >= 0)
        return cls(compact, _select_nodes(flat, index), index)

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
    ) -> dict[str, torch.Tensor]:
        """Return the model fields on their input axes, filling padding with zero.

        Rectangular inputs have a compact-to-padded node map. A flat batch
        carries its frame counts explicitly. The output definition distinguishes
        nodes from frames even for a batch of single-atom systems.
        """
        if self.node_index is None:
            result["n_node"] = self.graph.n_node
            return result
        frames = self.graph.n_node.shape[0]
        size = frames * width
        for key, value in result.items():
            field = fields.get(key)
            if value is None or (
                key not in extra_nodes and (field is None or not field.is_node_output())
            ):
                continue
            if self.node_index.numel() != size:
                value = expand_node_values(value, self.node_index, size)
            result[key] = value.reshape(frames, width, *value.shape[1:])
        return result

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


# Restrict a prepared batch to the calling thread and model. It never becomes
# module state, a DDP buffer, or part of the traced graph-lower interface.
_prepared: ContextVar[tuple[torch.nn.Module, BatchGraph | None] | None] = ContextVar(
    "prepared_batch_graph", default=None
)


@contextmanager
def use_batch_graph(model: torch.nn.Module, batch: BatchGraph | None) -> Iterator[None]:
    """Provide a prebuilt graph for the current forward pass."""
    token = _prepared.set((model, batch))
    try:
        yield
    finally:
        _prepared.reset(token)


@torch.no_grad()
def build_batch_graph(
    model: torch.nn.Module,
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    n_node: torch.Tensor | None,
    *,
    with_csr: bool = False,
) -> BatchGraph:
    """Build the discrete neighborhood before the lower creates its geometry leaves."""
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
    with_csr: bool = False,
) -> BatchGraph:
    """Return the current forward's geometry and observe its contacts once."""
    prepared = _prepared.get()
    batch = prepared[1] if prepared is not None and prepared[0] is model else None
    if batch is None:
        batch = build_batch_graph(
            model, method, coord, atype, box, n_node, with_csr=with_csr
        )
    model.observe_contacts(batch.graph, batch.atype)
    return batch
