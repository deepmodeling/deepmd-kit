# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch runtime helpers for the DPA4 edge cache."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )

_INT32_MAX = torch.iinfo(torch.int32).max


def canonical_slot_csr(
    graph: NeighborGraph,
    *,
    source: bool = True,
    destination: bool = True,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Extend the requested canonical CSR rows to include masked storage slots.

    Both input permutations describe physical edges only. In the canonical
    graph view, a guard at slot ``q`` has both endpoints at ``q % N``, where
    ``N`` includes halo nodes. For a prefix of ``k`` slots the number with
    remainder below row ``i`` is ``(k // N) * i + min(i, k % N)``.
    Subtracting the physical-prefix count gives the offset of each extended
    row. Physical edges retain the input CSR order; guards follow them in
    slot order. A mask transform discards the physical CSR, in which case
    the usual endpoint sort builds each requested view.
    """
    if (
        not graph.destination_sorted
        or graph.destination_row_ptr is None
        or graph.source_row_ptr is None
        or graph.source_order is None
    ):
        return {}
    n_node = graph.destination_row_ptr.shape[0] - 1
    n_slot = graph.edge_index.shape[1]
    if n_node == 0:
        return {}
    n_physical = graph.destination_row_ptr[-1]
    device = graph.edge_index.device
    rows = torch.arange(n_node + 1, dtype=torch.int64, device=device)
    guard_prefix = (
        (n_slot // n_node - n_physical // n_node) * rows
        + rows.clamp_max(n_slot % n_node)
        - torch.minimum(rows, n_physical % n_node)
    )
    pos = torch.arange(n_slot, dtype=torch.int64, device=device)
    physical = pos < n_physical
    guard_ordinal = (pos - n_physical) // n_node
    views = []
    if destination:
        views.append(("dst", pos, graph.edge_index[1], graph.destination_row_ptr))
    if source:
        # The permutation may omit the guard suffix. On an edgeless graph
        # every slot is a guard and the permutation may itself be empty.
        slot = pos
        if graph.source_order.shape[0]:
            index = torch.where(physical, pos, 0)
            slot = torch.where(physical, graph.source_order.index_select(0, index), pos)
        row = graph.edge_index[0].index_select(0, slot)
        views.append(("src", slot, row, graph.source_row_ptr))
    result = {}
    for endpoint, slot, row, ptr in views:
        target = guard_prefix.index_select(0, row) + torch.where(
            physical, pos, ptr.index_select(0, row + 1) + guard_ordinal
        )
        # Each physical edge and guard has a unique position in its row.
        order = torch.empty_like(pos).scatter(0, target, slot)
        result[endpoint] = order, ptr.index_select(0, rows) + guard_prefix
    return result


def cached_edge_csr(
    edge_cache: EdgeCache, endpoint: str, n_node: int | torch.SymInt
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the CSR view of one edge endpoint, built once per step.

    Several accelerated operators walk the edges of one endpoint in segment
    order: the fused convolution and the initial embedding on the CUDA path,
    the flash aggregation and the rotate-mix backward on the Triton path. They
    all share one edge set, so the sorted view is built once and kept on the
    edge cache; whichever consumer runs first pays for it.

    Parameters
    ----------
    edge_cache : EdgeCache
        The step's edge feature cache.
    endpoint : str
        ``"dst"`` or ``"src"``.
    n_node : int or torch.SymInt
        Number of nodes the endpoint indexes into.

    Returns
    -------
    tuple of torch.Tensor
        The stable sorting permutation with shape (E,) and the row pointer with
        shape (n_node + 1,), both int64. Stability fixes the within-segment
        edge order, which is what makes the segment reductions bitwise
        reproducible.
    """
    store = getattr(edge_cache, "csr_cache", None)
    cached = None if store is None else store.get(endpoint)
    if cached is not None:
        return cached
    key = getattr(edge_cache, endpoint)
    # A radix sort passes over every bit of its key type. The endpoint indices
    # lie in [0, n_node), so below 2**31 nodes the int32 narrowing is exact and
    # halves the passes; the stable permutation of equal key values is unique,
    # hence identical to the int64 sort. Larger graphs keep the int64 key. A
    # symbolic node count makes the comparison a shape guard; an exported graph
    # keeps the int32 branch, whose node count device memory bounds far below
    # 2**31.
    sort_key = key.to(torch.int32) if n_node <= _INT32_MAX else key
    order = torch.argsort(sort_key, dim=0, stable=True)
    counts = key.new_zeros(n_node).scatter_add(0, key, torch.ones_like(key))
    row_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)])
    if store is not None:
        store[endpoint] = (order, row_ptr)
    return order, row_ptr
