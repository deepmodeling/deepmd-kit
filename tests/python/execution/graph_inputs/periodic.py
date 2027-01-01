# SPDX-License-Identifier: LGPL-3.0-or-later
"""Periodic test graphs with folded endpoints or explicit halo rows."""

import dataclasses

import numpy as np
import torch

from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.exchange.local import (
    BorderPlan,
)
from deepmd.execution.geometry.compact import (
    CanonicalGraph,
    canonical_graph_from_neighbor_graph,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)


def periodic_images(
    points: torch.Tensor, side: float, cut: float, swaps: str = "self"
) -> tuple[torch.Tensor, torch.Tensor, BorderPlan]:
    """Append the periodic images within reach of a frame as halo rows.

    ``"self"`` receives every image in one swap. ``"lammps"`` emulates the six
    border swaps of one process of a LAMMPS brick decomposition: the atoms
    within ``cut`` of the lower face of a dimension travel as images beyond its
    upper face, then those within ``cut`` of the upper face below the lower
    face, both chosen among the atoms present before the first swap of the
    dimension, owned or received in an earlier dimension.

    Returns the positions of every row, owned first, the owner of every row
    and the border plan that refreshes the halo rows.
    """
    owned = points.shape[0]
    if swaps == "self":
        shifts = torch.cartesian_prod(*[points.new_tensor([-1.0, 0.0, 1.0])] * 3)
        shifts = side * shifts[shifts.abs().sum(-1) > 0]
        images = (points[None] + shifts[:, None]).reshape(-1, 3)
        near = (
            torch.cdist(images, points, compute_mode="donot_use_mm_for_euclid_dist")
            .amin(-1)
            .lt(cut)
        )
        local = torch.arange(owned, device=points.device)
        owner = torch.cat((local, local.repeat(shifts.shape[0])[near]))
        halo = owner.numel() - owned
        plan = BorderPlan(
            send_nodes=owner[owned:].to(torch.int32).contiguous(),
            swaps=torch.tensor([[0, 0, halo, halo, owned]], dtype=torch.int32),
            communicator=torch.zeros(1, dtype=torch.int64),
        )
        return torch.cat((points, images[near])), owner, plan
    if swaps != "lammps":
        raise ValueError(f"Unknown halo exchange layout: {swaps}")
    rows = list(points.cpu().numpy())
    owner = list(range(owned))
    table, send = [], []
    for dimension in range(3):
        present = len(rows)
        for shift in (side, -side):
            chosen = [
                i
                for i in range(present)
                if (
                    rows[i][dimension] < cut
                    if shift > 0
                    else rows[i][dimension] >= side - cut
                )
            ]
            first = len(rows)
            for i in chosen:
                image = rows[i].copy()
                image[dimension] += shift
                rows.append(image)
                owner.append(owner[i])
            table.append([0, 0, len(chosen), len(chosen), first])
            send.extend(chosen)
    plan = BorderPlan(
        send_nodes=torch.tensor(send, dtype=torch.int32, device=points.device),
        swaps=torch.tensor(table, dtype=torch.int32),
        communicator=torch.zeros(1, dtype=torch.int64),
    )
    return (
        torch.as_tensor(np.array(rows), device=points.device),
        torch.tensor(owner, device=points.device),
        plan,
    )


def neighbor_graph(
    points: torch.Tensor, owned: int, cut: float, owner: torch.Tensor | None = None
) -> NeighborGraph:
    """The destination-major graph of the rows of the first ``owned`` atoms.

    Every atom within ``cut`` of an owned atom is the source of one of its
    edges. The node set holds every atom, the rows of the others without
    edges, or, given the ``owner`` of every atom, the owned atoms alone, every
    edge then leading from the owner of its source.
    """
    # The direct distance keeps the separation of an atom from itself exact,
    # which the matrix-product form rounds to a small positive value.
    distance = torch.cdist(
        points[:owned], points, compute_mode="donot_use_mm_for_euclid_dist"
    )
    within = distance < cut
    within.fill_diagonal_(False)
    destination, source = torch.nonzero(within, as_tuple=True)
    edge_vec = (points[source] - points[destination]).to(torch.float32)
    node_count = points.shape[0]
    if owner is not None:
        source = owner[source]
        node_count = owned
    graph = NeighborGraph(
        n_node=torch.tensor([node_count], device=points.device),
        edge_index=torch.stack((source, destination)),
        edge_vec=edge_vec,
        edge_mask=torch.ones(source.shape[0], dtype=torch.bool, device=points.device),
        n_local=torch.tensor([owned], device=points.device),
    )
    return attach_edge_csr(graph, node_count, canonicalize=True)


def compact_graph(
    points: torch.Tensor, owned: int, cut: float, owner: torch.Tensor | None = None
) -> CanonicalGraph:
    """The compact graph of :func:`neighbor_graph`."""
    return canonical_graph_from_neighbor_graph(
        neighbor_graph(points, owned, cut, owner)
    )


def with_guards(graph: CanonicalGraph, count: int) -> CanonicalGraph:
    """The graph with ``count`` guard slots past its physical edges.

    The Kokkos builder hands over its edge arrays at their reserved extent: a
    guard slot carries a zero bond vector on node zero and lies outside every
    CSR row, the source order mapping it to itself.
    """
    storage = graph.source.shape[0]
    return dataclasses.replace(
        graph,
        source=torch.cat((graph.source, graph.source.new_zeros(count))),
        edge_vec=torch.cat((graph.edge_vec, graph.edge_vec.new_zeros(count, 3))),
        source_order=torch.cat(
            (
                graph.source_order,
                torch.arange(
                    storage,
                    storage + count,
                    device=graph.source_order.device,
                    dtype=graph.source_order.dtype,
                ),
            )
        ),
    )
