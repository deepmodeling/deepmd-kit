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
    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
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
