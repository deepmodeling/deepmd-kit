# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import torch

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)


def assert_csr_consistent(graph: NeighborGraph) -> None:
    """Check both CSR views against masked endpoints, independently of edge order."""
    n_nodes = int(to_numpy_array(graph.n_node).sum())
    mask = to_numpy_array(graph.edge_mask)
    indices = to_numpy_array(graph.edge_index)
    for axis, order, row_ptr in (
        (0, graph.source_order, graph.source_row_ptr),
        (1, graph.destination_order, graph.destination_row_ptr),
    ):
        keys = np.where(mask, indices[axis], n_nodes)
        np.testing.assert_array_equal(
            to_numpy_array(order), np.argsort(keys, kind="stable")
        )
        counts = np.bincount(indices[axis, mask], minlength=n_nodes)
        np.testing.assert_array_equal(
            to_numpy_array(row_ptr), np.concatenate(([0], np.cumsum(counts)))
        )


def graph_system(
    periodic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    coord = torch.tensor(
        [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 1.1, 0.0], [1.8, 1.8, 0.0]],
        dtype=torch.float64,
    )
    box = torch.eye(3, dtype=torch.float64) * 3.0 if periodic else None
    atype = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64)
    return coord, atype, box


def edge_multiset(graph: NeighborGraph) -> list[tuple[int, int, tuple[float, ...]]]:
    """Return valid directed image edges with their multiplicities."""
    src, dst = to_numpy_array(graph.edge_index)
    vector = to_numpy_array(graph.edge_vec)
    return sorted(
        (int(src[k]), int(dst[k]), tuple(np.round(vector[k], 10)))
        for k in np.flatnonzero(to_numpy_array(graph.edge_mask))
    )
