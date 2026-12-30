# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact graph inputs for charge readout and routing."""

import numpy as np
import pytest
import torch

from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

from ....support.long_range import (
    _tensor,
)

REQUIRES_CANONICAL = pytest.mark.skipif(
    not is_nvidia(env.DEVICE), reason="the compact canonical lower requires NVIDIA"
)


def _canonical_inputs(
    model: torch.nn.Module,
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None,
) -> tuple:
    """The compact canonical graph of the frames, as one rank builds it, and the node inputs of the module."""
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
        build_neighbor_graph,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        canonical_graph_from_neighbor_graph,
    )

    nf = atype.shape[0]
    cells = None if box is None else box.reshape(nf, 9)
    graph = build_neighbor_graph(
        coord, atype, cells, model.get_rcut(), canonicalize=True
    )
    n_node = torch.as_tensor(graph.n_node, dtype=torch.int64, device=env.DEVICE)
    graph = NeighborGraph(
        n_node=n_node,
        n_local=n_node,
        edge_index=torch.as_tensor(graph.edge_index, device=env.DEVICE),
        edge_vec=torch.as_tensor(
            graph.edge_vec, dtype=torch.float32, device=env.DEVICE
        ),
        edge_mask=torch.as_tensor(graph.edge_mask, device=env.DEVICE),
        destination_order=torch.as_tensor(graph.destination_order, device=env.DEVICE),
        destination_row_ptr=torch.as_tensor(
            graph.destination_row_ptr, dtype=torch.int64, device=env.DEVICE
        ),
        source_order=torch.as_tensor(graph.source_order, device=env.DEVICE),
        source_row_ptr=torch.as_tensor(
            graph.source_row_ptr, dtype=torch.int64, device=env.DEVICE
        ),
        destination_sorted=bool(graph.destination_sorted),
    )
    compact = canonical_graph_from_neighbor_graph(graph)
    return (
        _tensor(atype.reshape(-1), torch.int64),
        compact,
        _tensor(coord.reshape(-1, 3)),
        None if cells is None else torch.as_tensor(cells, dtype=torch.float64),
    )
