# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-agnostic CSR topology helpers for :class:`NeighborGraph`."""

from __future__ import (
    annotations,
)

from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import array_api_compat
import torch

from deepmd.dpmodel.neighbor.local.graph import (
    apply_pair_exclusion,
)
from deepmd.tensors.segments import (
    masked_endpoint_csr,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


class EdgeCSR(NamedTuple):
    """Edge payload and the two permutations addressing its final order."""

    edge_index: Array
    edge_vec: Array
    edge_mask: Array
    destination_order: Array
    destination_row_ptr: Array
    source_order: Array
    source_row_ptr: Array


def build_edge_csr(
    edge_index: Array,
    edge_vec: Array,
    edge_mask: Array,
    n_nodes: int,
    canonicalize: bool = False,
    destination_sorted: bool = False,
    *,
    destination_row_ptr: Array | None = None,
) -> EdgeCSR:
    """Build destination/source CSR views of an edge payload.

    By default, both views store permutations into the original edge stream.
    With ``canonicalize=True``, a stable destination permutation is applied to
    every edge field, masked entries move to the suffix, and
    ``destination_order`` becomes the identity. Stable ordering preserves the
    incoming order within each destination segment.

    ``destination_sorted`` declares that the payload already satisfies that
    layout, which a search emitting its pairs grouped by center does for free.
    The destination permutation is then the identity and the row pointers
    follow from one search over the destination column, so the sort and the
    reordering of every edge field are both skipped.

    Parameters
    ----------
    edge_index : Array
        Edge endpoints with shape ``(2, E)`` in ``[source, destination]`` order.
    edge_vec : Array
        Edge vectors with shape ``(E, 3)``.
    edge_mask : Array
        Real-edge mask with shape ``(E,)``.
    n_nodes : int
        Number of nodes in the flat graph.
    canonicalize : bool, default: False
        Whether to reorder the payload into destination-major form.
    destination_sorted : bool, default: False
        Whether the real edges are already grouped by destination in ascending
        order with masked entries confined to the suffix.
    destination_row_ptr
        Existing offsets for a destination-major active prefix. The payload
        stays in order and the destination permutation is the identity.

    Returns
    -------
    edge_index : Array
        Edge endpoints with shape ``(2, E)``.
    edge_vec : Array
        Edge vectors with shape ``(E, 3)``.
    edge_mask : Array
        Real-edge mask.
    destination_order : Array
        Edge indices grouped by destination with shape ``(E,)`` and the same
        dtype as ``edge_index``.
    destination_row_ptr : Array
        Destination CSR offsets with shape ``(N + 1,)`` and dtype int64.
    source_order : Array
        Edge indices grouped by source with shape ``(E,)`` and the same dtype
        as ``edge_index``.
    source_row_ptr : Array
        Source CSR offsets with shape ``(N + 1,)`` and dtype int64.

    Raises
    ------
    OverflowError
        If an int32 edge payload has more than ``2**31 - 1`` entries.
    """
    xp = array_api_compat.array_namespace(edge_index)
    device = edge_index.device
    edge_count = edge_index.shape[1]
    if (
        edge_index.dtype == xp.int32
        and isinstance(edge_count, int)
        and edge_count > 2**31 - 1
    ):
        raise OverflowError(
            "int32 edge payload cannot represent a permutation of more than "
            "2**31 - 1 edges"
        )
    if destination_row_ptr is None:
        destination_order, destination_row_ptr = masked_endpoint_csr(
            edge_index[1, :], edge_mask, n_nodes, presorted=destination_sorted
        )
    else:
        destination_sorted = True
        destination_order = xp.arange(edge_count, dtype=edge_index.dtype, device=device)
        destination_row_ptr = xp.astype(destination_row_ptr, xp.int64, copy=False)
    if canonicalize and not destination_sorted:
        edge_index = xp.take(edge_index, destination_order, axis=1)
        edge_vec = xp.take(edge_vec, destination_order, axis=0)
        edge_mask = xp.take(edge_mask, destination_order, axis=0)
        destination_order = xp.arange(edge_count, dtype=edge_index.dtype, device=device)
    # The source permutation addresses the final payload, including any
    # stable destination reordering.
    source_order, source_row_ptr = masked_endpoint_csr(
        edge_index[0, :], edge_mask, n_nodes
    )
    return EdgeCSR(
        edge_index,
        edge_vec,
        edge_mask,
        xp.astype(destination_order, edge_index.dtype, copy=False),
        destination_row_ptr,
        xp.astype(source_order, edge_index.dtype, copy=False),
        source_row_ptr,
    )


def attach_edge_csr(
    graph: NeighborGraph,
    n_nodes: int,
    canonicalize: bool = False,
    destination_sorted: bool = False,
    *,
    destination_row_ptr: Array | None = None,
    presorted: bool = False,
) -> NeighborGraph:
    """Attach destination/source CSR views to an edge graph.

    Parameters
    ----------
    graph : NeighborGraph
        The graph whose current edge payload and mask define the CSR views.
    n_nodes : int
        Number of nodes on the flat graph axis.
    canonicalize : bool, default: False
        Whether to reorder the payload into destination-major form.
    destination_sorted : bool, default: False
        Whether the payload already carries that layout, in which case the
        reordering is skipped.
    destination_row_ptr
        Reusable offsets of an already grouped active prefix.
    presorted
        Skip destination sorting for a grouped active prefix without
        promising a destination-major layout to graph consumers.

    Returns
    -------
    NeighborGraph
        A copy carrying CSR views consistent with its edge payload and mask.

    Raises
    ------
    ValueError
        If canonicalization would invalidate neighbor ranks.
    """
    if graph.selection is not None:
        if canonicalize:
            raise ValueError("Canonicalization cannot reorder ranked neighbors.")
        # Ordered ranks can contain interior holes. Only a contiguous active
        # prefix permits a CSR view with an identity permutation.
        destination_sorted = destination_sorted and presorted
        destination_row_ptr = None
    csr = build_edge_csr(
        graph.edge_index,
        graph.edge_vec,
        graph.edge_mask,
        n_nodes,
        canonicalize=canonicalize,
        destination_sorted=destination_sorted or presorted,
        destination_row_ptr=destination_row_ptr,
    )
    return replace(
        graph,
        edge_index=csr.edge_index,
        edge_vec=csr.edge_vec,
        edge_mask=csr.edge_mask,
        destination_order=csr.destination_order,
        destination_row_ptr=csr.destination_row_ptr,
        source_order=csr.source_order,
        source_row_ptr=csr.source_row_ptr,
        destination_sorted=(
            canonicalize or destination_sorted or destination_row_ptr is not None
        ),
    )


def canonicalize_neighbor_graph(
    graph: NeighborGraph,
    n_nodes: int,
) -> NeighborGraph:
    """Return a destination-major edge graph.

    Generic graph builders preserve the incoming edge order. Deployment
    adapters call this function when their ABI guarantees a destination-major
    payload and identity destination permutation.

    Parameters
    ----------
    graph : NeighborGraph
        The graph to canonicalize.
    n_nodes : int
        Number of nodes on the flat graph axis.

    Returns
    -------
    NeighborGraph
        A graph with every edge field reordered consistently and
        ``destination_sorted=True``.

    Raises
    ------
    ValueError
        If reordering would invalidate neighbor ranks.
    """
    return attach_edge_csr(graph, n_nodes, canonicalize=True)


def order_full_neighbors(graph: NeighborGraph, nodes: int) -> NeighborGraph:
    """Fix the reduction order of a full graph and keep endpoint views aligned.

    Parallel searches can emit a center's neighbors in any order. Repeated
    periodic images share their endpoints, so the relative position completes
    the key. Guard rows stay outside the active prefix. Ranked slots retain
    the producer's order and never pass through this operation.
    """
    if not torch.are_deterministic_algorithms_enabled():
        return graph
    src, dst = graph.edge_index
    x, y, z = graph.edge_vec.detach().unbind(1)
    order = torch.argsort(z, stable=True)
    for key in (y, x, src, torch.where(graph.edge_mask, dst, nodes)):
        order = order[torch.argsort(key[order], stable=True)]
    graph.edge_index = graph.edge_index.index_select(1, order)
    graph.edge_vec = graph.edge_vec.index_select(0, order)
    graph.edge_mask = graph.edge_mask.index_select(0, order)
    if graph.destination_order is not None or graph.source_order is not None:
        return attach_edge_csr(graph, nodes, destination_sorted=True)
    return graph


def finalize_neighbor_graph(
    graph: NeighborGraph,
    n_nodes: int,
    *,
    atype: Array,
    pair_excl: PairExclusions | None,
    compact: bool,
    with_csr: bool,
    canonicalize: bool = False,
    destination_sorted: bool = False,
    destination_row_ptr: Array | None = None,
    presorted: bool = False,
) -> NeighborGraph:
    """Apply pair exclusions before attaching CSR views to a search result.

    The input graph carries geometric edges and any guards, without CSR.
    A destination-major search may supply the offsets of its active prefix.
    Masking pairs invalidates those offsets and can leave holes in that prefix.
    Stable compaction restores a contiguous prefix without changing its order.
    A search can declare a grouped prefix with presorted while reserving
    destination_sorted for an explicit ordering guarantee.
    """
    if pair_excl is not None:
        xp = array_api_compat.array_namespace(graph.edge_mask)
        types = xp.asarray(atype, device=graph.edge_mask.device)
        filtered = apply_pair_exclusion(
            graph, xp.reshape(types, (-1,)), pair_excl, compact=compact
        )
        if filtered is not graph:
            presorted = presorted and compact
            destination_sorted = destination_sorted and compact
            destination_row_ptr = None
        graph = filtered
    if not (with_csr or canonicalize):
        return graph
    return attach_edge_csr(
        graph,
        n_nodes,
        canonicalize=canonicalize,
        destination_sorted=destination_sorted,
        destination_row_ptr=destination_row_ptr,
        presorted=presorted,
    )
