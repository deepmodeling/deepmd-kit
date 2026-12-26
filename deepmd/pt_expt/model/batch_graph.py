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

from deepmd.dpmodel.utils.neighbor_graph import (
    NeighborGraph,
    compact_nodes,
)
from deepmd.pt_expt.utils import (
    graph_builder,
)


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
        return cls(compact, flat[index], index)

    def topologies(
        self, atomic: torch.nn.Module, coord: torch.Tensor, box: torch.Tensor | None
    ) -> dict[str, Any]:
        """Build any additional neighborhoods on the same compact node axis."""
        if not atomic.required_topologies():
            return {}
        positions = coord.detach().reshape(-1, 3)
        if self.node_index is not None:
            positions = positions[self.node_index]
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
