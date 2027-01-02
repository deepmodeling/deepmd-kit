# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reusable DPA4C cluster graphs and compact layouts."""

import copy
import dataclasses
import functools
from collections.abc import (
    Iterator,
    Sequence,
)
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.search.method import (
    build_neighbor_graph_for_method,
)


def _build_graph(
    descriptor: DescrptDPA4C,
    canonical: bool,
    node_count: int = 24,
    side: float = 5.0,
    frames: int = 1,
    types: Sequence[int] = (0, 1),
) -> tuple[NeighborGraph, torch.Tensor]:
    """Return a graph of ``frames`` random clusters of ``node_count`` atoms.

    The atoms of each frame are uniform in a cube of ``side`` Å, and atom ``i``
    carries type ``types[i % len(types)]``.
    """
    template = _graph_template(
        descriptor.rcut,
        canonical,
        node_count,
        side,
        frames,
        tuple(types),
        descriptor.stddev.device,
    )
    # Every caller owns its tensors: gradient leaves, masks, CSR buffers and
    # atom types may be changed without contaminating another parameter case.
    return copy.deepcopy(template)


@functools.lru_cache(maxsize=1)
def _graph_template(
    rcut: float,
    canonical: bool,
    node_count: int,
    side: float,
    frames: int,
    types: tuple[int, ...],
    device: torch.device,
) -> tuple[NeighborGraph, torch.Tensor]:
    """Build the last geometry once, independent of descriptor channels.

    Large slotted/tiling cases repeatedly use the same geometry across channel,
    degree and compression variants. The cell list uses spatial bins
    on large clusters to avoid a quadratic distance matrix. Keep only one
    template so the CUDA matrix cannot accumulate GPU graphs.
    """
    generator = torch.Generator(device=device).manual_seed(23)
    coordinate = torch.rand(
        frames,
        node_count,
        3,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    coordinate = coordinate * side
    pattern = torch.as_tensor(list(types), device=device)
    atype = pattern[torch.arange(node_count, device=device) % len(types)].repeat(
        frames, 1
    )
    graph = _cluster_graph(
        coordinate.cpu(), atype.cpu(), rcut, device=device, canonical=canonical
    )
    return graph, atype.flatten()


def _cluster_graph(
    coordinate: torch.Tensor,
    atype: torch.Tensor,
    rcut: float,
    *,
    device: torch.device,
    canonical: bool,
    box: torch.Tensor | None = None,
) -> NeighborGraph:
    """Enumerate small samples directly and bin large clusters on the host."""
    method = "dense" if atype.shape[1] <= 256 else "cell"
    edges = build_neighbor_graph_for_method(method, coordinate, atype, box, rcut, None)
    graph = NeighborGraph(
        n_node=edges.n_node.to(device),
        edge_index=edges.edge_index.to(device),
        edge_vec=edges.edge_vec.to(device),
        edge_mask=edges.edge_mask.to(device),
    )
    if not canonical or method == "cell":
        # Reverse the payload to exercise indirection. For a canonical cluster,
        # sort by source before the stable destination sort to recover the
        # within-row order of dense enumeration.
        order = (
            graph.edge_index[0].argsort(stable=True)
            if canonical
            else torch.arange(len(graph.edge_vec) - 1, -1, -1, device=device)
        )
        graph.edge_index = graph.edge_index[:, order]
        graph.edge_vec = graph.edge_vec[order]
        graph.edge_mask = graph.edge_mask[order]
    return attach_edge_csr(graph, atype.numel(), canonicalize=canonical)


@pytest.fixture(scope="module", autouse=True)
def release_graph_template() -> Iterator[None]:
    """Release the cached GPU graph when the module finishes."""
    yield
    _graph_template.cache_clear()


def _canonical_cluster(
    descriptor: DescrptDPA4C,
    node_count: int = 40,
    side: float = 5.0,
    *,
    frames: int = 1,
    types: Sequence[int] = (0, 1),
    halo: int = 0,
) -> tuple[NeighborGraph, Any, torch.Tensor]:
    """Return the neighbor graph, the compact canonical graph and the types of a cluster."""
    from deepmd.execution.geometry.compact import (
        canonical_graph_from_neighbor_graph,
    )

    neighbor_graph, atype = _build_graph(
        descriptor,
        canonical=True,
        node_count=node_count,
        side=side,
        frames=frames,
        types=types,
    )
    graph = canonical_graph_from_neighbor_graph(
        dataclasses.replace(neighbor_graph, n_local=neighbor_graph.n_node - halo)
    )
    return neighbor_graph, graph, atype


def _device_filling_nodes() -> int:
    """Fill two 24-row blocks per multiprocessor plus a partial block.

    This is the largest co-scheduling threshold across all scan families.
    """
    return 2 * 24 * torch.cuda.get_device_properties("cuda").multi_processor_count + 17


def _empty_graph(device: str, nodes: int = 0) -> tuple[NeighborGraph, torch.Tensor]:
    """An empty edge axis may accompany an empty or a nonempty node axis."""
    counts = torch.tensor([nodes], dtype=torch.int64, device=device)
    order = counts.new_empty(0)
    rows = counts.new_zeros(nodes + 1)
    graph = NeighborGraph(
        n_node=counts,
        n_local=counts,
        edge_index=order.view(2, 0),
        edge_vec=torch.empty(0, 3, dtype=torch.float32, device=device),
        edge_mask=order.bool(),
        destination_order=order,
        destination_row_ptr=rows,
        source_order=order,
        source_row_ptr=rows,
    )
    return graph, torch.arange(nodes, device=device) % 2
