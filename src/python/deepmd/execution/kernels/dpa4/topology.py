# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stable endpoint permutations for DPA4 segment reductions."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )

_INT32_MAX = torch.iinfo(torch.int32).max


def edge_csr(
    key: torch.Tensor, n_node: int | torch.SymInt
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build the CSR view of one endpoint array.

    Parameters
    ----------
    key : torch.Tensor
        Endpoint indices with shape (E,).
    n_node : int or torch.SymInt
        Number of nodes the endpoints index into.

    Returns
    -------
    tuple of torch.Tensor
        The stable sorting permutation with shape (E,) and the row pointer with
        shape (n_node + 1,). Stability fixes the within-segment edge order, which
        is what makes the operator's segment reductions bitwise reproducible.
    """
    # Narrow keys only when the node bound is known. The symbolic node axis
    # of an exported graph can be unbounded.
    narrow = isinstance(n_node, int) and n_node <= _INT32_MAX
    sort_key = key.to(torch.int32) if narrow else key
    order = torch.argsort(sort_key, dim=0, stable=True)
    counts = key.new_zeros(n_node).scatter_add(0, key, torch.ones_like(key))
    row_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)])
    return order, row_ptr


def cached_edge_csr(
    edge_cache: EdgeCache, endpoint: str, n_node: int | torch.SymInt
) -> tuple[torch.Tensor, torch.Tensor]:
    """Share the stable CSR view of ``src`` or ``dst`` within one forward pass.

    A canonical graph can supply the view including masked storage slots.
    Otherwise the first consumer builds it from the endpoint indices.
    """
    store = getattr(edge_cache, "csr_cache", None)
    if store is None:
        return edge_csr(getattr(edge_cache, endpoint), n_node)
    if endpoint not in store:
        store[endpoint] = edge_csr(getattr(edge_cache, endpoint), n_node)
    return store[endpoint]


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
