# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-ownership graphs for DPA4C."""

import torch

from deepmd.execution.geometry.compact import (
    CanonicalGraph,
    canonical_graph_from_neighbor_graph,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)


def compact_sample(model: torch.nn.Module) -> tuple[GraphInputs, CanonicalGraph]:
    """Bind the same destination-major, fully owned frame to both graph layouts."""
    nodes = 24
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(31)
    coord = 5.0 * torch.rand(
        1, nodes, 3, dtype=torch.float32, device=device, generator=generator
    )
    atype = torch.arange(nodes, device=device).reshape(1, -1) % 2
    graph = build_neighbor_graph(
        coord, atype, None, model.get_rcut(), canonicalize=True, with_csr=True
    )
    graph.n_local = graph.n_node.clone()
    return GraphInputs(graph, atype.reshape(-1)), canonical_graph_from_neighbor_graph(
        graph
    )
