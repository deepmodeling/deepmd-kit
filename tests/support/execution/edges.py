# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check physical image edges and both endpoint orderings."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch

from deepmd.tensors.array_api import (
    to_numpy_array,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.execution.geometry.compact import (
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


def _validate_permutation_csr(
    endpoint: torch.Tensor,
    name: str,
    order: torch.Tensor,
    row_ptr: torch.Tensor,
    node_count: int,
    *,
    identity: bool = False,
) -> torch.Tensor:
    """Check endpoint grouping and return the slots covered by the CSR rows."""
    device = endpoint.device
    if row_ptr.dtype != torch.int64 or row_ptr.shape != (node_count + 1,):
        raise ValueError(
            f"graph export requires {name}_row_ptr with shape (N + 1,) and dtype int64"
        )
    if row_ptr.device != device or order.device != device:
        raise ValueError(f"graph export requires {name} CSR on the edge device")
    count = int(row_ptr[-1])
    if (
        int(row_ptr[0]) != 0
        or count > endpoint.numel()
        or not bool(torch.all(row_ptr[1:] >= row_ptr[:-1]))
    ):
        raise ValueError(f"graph export received invalid {name}_row_ptr")
    if order.dtype not in (torch.int32, torch.int64) or order.shape != endpoint.shape:
        raise ValueError(
            f"graph export requires {name}_order with shape (E,) and integer dtype"
        )
    slots = torch.arange(order.numel(), dtype=order.dtype, device=device)
    if identity:
        if not torch.equal(order, slots):
            raise ValueError(
                "destination_sorted=True requires an identity destination_order"
            )
    elif not torch.equal(torch.sort(order).values, slots):
        raise ValueError(
            f"graph export requires {name}_order to be an edge permutation"
        )

    covered = order[:count]
    nodes = torch.repeat_interleave(
        torch.arange(node_count, dtype=endpoint.dtype, device=device),
        row_ptr.diff(),
        output_size=count,
    )
    if not torch.equal(endpoint[covered], nodes):
        raise ValueError(
            f"graph export received {name}_order entries outside their CSR rows"
        )
    mask = torch.zeros_like(endpoint, dtype=torch.bool)
    mask[covered] = True
    return mask


def validate_graph_csr_for_export(
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    destination_order: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    source_order: torch.Tensor,
    source_row_ptr: torch.Tensor,
    node_count: int,
    *,
    destination_sorted: bool,
) -> None:
    """Validate concrete graph CSR inputs before graph-form export tracing.

    Parameters
    ----------
    edge_index : torch.Tensor
        Edge endpoints with shape ``(2, E)`` and integer dtype.
    edge_mask : torch.Tensor
        Valid-edge mask with shape ``(E,)`` and dtype bool.
    destination_order, source_order : torch.Tensor
        Edge permutations with shape ``(E,)``.
    destination_row_ptr, source_row_ptr : torch.Tensor
        CSR offsets with shape ``(N + 1,)`` and dtype int64.
    node_count : int
        Number of nodes on the flat graph axis.
    destination_sorted : bool
        Whether the exported descriptor addresses destination rows directly.

    Raises
    ------
    ValueError
        If an order is not a permutation, the two views do not cover the
        same edges, an active edge is missing, or a destination-sorted
        graph has a nonidentity destination order.

    Notes
    -----
    This function validates concrete trace inputs only. It must execute before
    ``make_fx`` or ``torch.export`` so it does not add inference operations.
    """
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("graph export requires edge_index with shape (2, E)")
    if edge_index.dtype not in (torch.int32, torch.int64):
        raise ValueError("graph export requires integer edge_index")
    edge_count = edge_index.shape[1]
    if (
        edge_mask.shape != (edge_count,)
        or edge_mask.dtype != torch.bool
        or edge_mask.device != edge_index.device
    ):
        raise ValueError("graph export requires a bool edge_mask with shape (E,)")

    destination = _validate_permutation_csr(
        edge_index[1],
        "destination",
        destination_order,
        destination_row_ptr,
        node_count,
        identity=destination_sorted,
    )
    source = _validate_permutation_csr(
        edge_index[0],
        "source",
        source_order,
        source_row_ptr,
        node_count,
    )
    # Exclusions can mask a physical edge after both views have been built.
    # A guard belongs to neither view, and every active slot belongs to both.
    if not torch.equal(destination, source):
        raise ValueError("graph export requires both CSR views to cover the same slots")
    if bool((edge_mask & ~destination).any()):
        raise ValueError("graph export received an active edge outside the CSR rows")
