# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)

if TYPE_CHECKING:
    import torch

    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        CanonicalGraph,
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


def assert_canonical_edges(
    graph: CanonicalGraph,
    center: torch.Tensor,
    source: torch.Tensor,
    vectors: torch.Tensor,
    *,
    tolerance: float = 0.0,
) -> None:
    """Compare compact rows, source ordering and physical edges with a reference."""
    nodes = int(to_numpy_array(graph.n_node).sum())
    dst, src = to_numpy_array(center), to_numpy_array(source)
    vec = to_numpy_array(vectors.float())
    degrees = np.bincount(dst, minlength=nodes)
    np.testing.assert_array_equal(
        to_numpy_array(graph.destination_row_ptr), np.r_[0, np.cumsum(degrees)]
    )
    np.testing.assert_array_equal(
        to_numpy_array(graph.source_row_ptr),
        np.r_[0, np.cumsum(np.bincount(src, minlength=nodes))],
    )
    count = len(dst)
    actual_dst = np.repeat(np.arange(nodes), degrees)
    actual_src = to_numpy_array(graph.source[:count])
    actual_vec = to_numpy_array(graph.edge_vec[:count])
    np.testing.assert_array_equal(
        to_numpy_array(graph.source_order[:count]),
        np.argsort(actual_src, kind="stable"),
    )
    # Multiple periodic images of one pair can arrive in different orders.
    actual = np.lexsort((*actual_vec.T[::-1], actual_src, actual_dst))
    expected = np.lexsort((*vec.T[::-1], src, dst))
    np.testing.assert_array_equal(actual_dst[actual], dst[expected])
    np.testing.assert_array_equal(actual_src[actual], src[expected])
    np.testing.assert_allclose(
        actual_vec[actual], vec[expected], rtol=tolerance, atol=tolerance
    )


def graph_system(
    periodic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    import torch

    coord = torch.tensor(
        [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 1.1, 0.0], [1.8, 1.8, 0.0]],
        dtype=torch.float64,
    )
    box = torch.eye(3, dtype=torch.float64) * 3.0 if periodic else None
    atype = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64)
    return coord, atype, box


def edge_multiset(
    graph: NeighborGraph, decimals: int = 10
) -> list[tuple[int, int, tuple[float, ...]]]:
    """Return valid directed image edges with their multiplicities."""
    src, dst = to_numpy_array(graph.edge_index)
    vector = to_numpy_array(graph.edge_vec)
    return sorted(
        (int(src[k]), int(dst[k]), tuple(np.round(vector[k], decimals)))
        for k in np.flatnonzero(to_numpy_array(graph.edge_mask))
    )
