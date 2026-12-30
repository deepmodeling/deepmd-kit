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

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        Array,
    )

    from .graph import (
        NeighborGraph,
    )


def masked_endpoint_csr(
    endpoint: Array, edge_mask: Array | None, n_nodes: int, *, presorted: bool = False
) -> tuple[Array, Array]:
    """Group active edges by one endpoint, keeping masked slots beyond all rows.

    A sorted input has ascending endpoints and a contiguous masked suffix.
    The permutation has the native index width of the sorting operation.
    """
    xp = array_api_compat.array_namespace(endpoint)
    device = array_api_compat.device(endpoint)
    # A constant sentinel leaves the node count symbolic during export. Sorting
    # 32-bit keys on CUDA does not restrict the width of the edge permutation.
    dtype = endpoint.dtype
    if array_api_compat.is_torch_array(endpoint) and n_nodes < xp.iinfo(xp.int32).max:
        dtype = xp.int32
    keys = xp.astype(endpoint, dtype, copy=False)
    if edge_mask is not None:
        keys = xp.where(edge_mask, keys, xp.iinfo(dtype).max)
    if presorted:
        ordered = keys
        order = xp.arange(endpoint.shape[0], dtype=endpoint.dtype, device=device)
    elif array_api_compat.is_torch_array(endpoint):
        ordered, order = keys.sort(stable=True)
    else:
        order = xp.argsort(keys, stable=True)
        ordered = xp.take(keys, order, axis=0)
    boundaries = xp.arange(n_nodes + 1, dtype=dtype, device=device)
    rows = xp.searchsorted(ordered, boundaries, side="left")
    return order, xp.astype(rows, xp.int64, copy=False)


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
    device = array_api_compat.device(edge_index)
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
        If canonicalization would invalidate angle indices or neighbor ranks.
    """
    if graph.selection is not None:
        if canonicalize:
            raise ValueError("Canonicalization cannot reorder ranked neighbors.")
        # Ordered ranks can contain interior holes. Only a contiguous active
        # prefix permits a CSR view with an identity permutation.
        destination_sorted = destination_sorted and presorted
        destination_row_ptr = None
    if canonicalize and graph.angle_index is not None:
        raise ValueError("cannot canonicalize a graph with angle indices")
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
        If reordering would invalidate angle indices or neighbor ranks.
    """
    return attach_edge_csr(graph, n_nodes, canonicalize=True)
