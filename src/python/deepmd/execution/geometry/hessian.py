# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cartesian Hessians and their products through all active geometry leaves."""

from collections.abc import (
    Iterator,
    Sequence,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.neighbor.graph import (
    KGrid,
    MeshGrid,
    NeighborGraph,
    PairGraph,
    edge_force_virial,
    expand_node_values,
)
from deepmd.execution.geometry.topology import (
    active_topology_leaves,
    topology_force_virial,
)


def hessian_directions(
    slots: torch.Tensor,
    nloc: int,
    dtype: torch.dtype,
    *,
    block_size: int | None = 32,
) -> Iterator[torch.Tensor]:
    """Yield blocks of local Cartesian basis vectors on a flat force axis.

    Independent frames share a direction for each local Cartesian component.
    A missing slot seeds no force, while all periodic images of a dense node
    receive its direction. Each block has shape (K, N, 3) where K is
    at most block_size. A block size of None yields the entire basis.
    """
    xyz = torch.arange(3, dtype=torch.int64, device=slots.device)
    components = slots.reshape(-1, 1) * 3 + xyz
    width = 3 * nloc
    block = max(width, 1) if block_size is None else block_size
    for start in range(0, width, block):
        rows = torch.arange(
            start, min(start + block, width), dtype=torch.int64, device=slots.device
        )
        yield (rows[:, None, None] == components).to(dtype)


def _force_vjp(
    force: torch.Tensor,
    leaves: tuple[torch.Tensor, ...],
    directions: torch.Tensor,
    create_graph: bool,
) -> tuple[torch.Tensor, ...]:
    """Differentiate a block of force projections on the same energy tape.

    The leading axis of directions is independent of the physical batch.
    Keeping the direction index next to xyz lets the force-only scatter
    apply the same signed endpoint sums to all columns at once.
    """

    def project(direction: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return torch.autograd.grad(
            force,
            leaves,
            grad_outputs=direction,
            create_graph=create_graph,
            retain_graph=True,
        )

    # Several vmap batching rules query concrete tensor sizes, specializing
    # symbolic edge and node axes. Trace each direction on the shared tape
    # so the compiled lower accepts graphs with different cardinalities.
    if directions.shape[0] == 1:
        return tuple(g.reshape(-1, 3) for g in project(directions[0]))
    if get_proxy_mode() is not None:
        rows = [project(direction) for direction in directions.unbind(0)]
        gradients = tuple(torch.stack(parts) for parts in zip(*rows, strict=True))
    else:
        gradients = torch.vmap(project)(directions)
    return tuple(
        g.movedim(0, -1).reshape(-1, 3 * directions.shape[0]) for g in gradients
    )


def graph_hessian_products(
    force: torch.Tensor,
    graph: NeighborGraph,
    topologies: Sequence[PairGraph | KGrid | MeshGrid],
    *,
    create_graph: bool,
    probes: torch.Tensor | None = None,
    layout: tuple[torch.Tensor, int] | None = None,
) -> torch.Tensor:
    """Pull back force projections through all active coordinate leaves.

    For a local direction z, -d(F.z)/dR is H.z. Cartesian leaves give the
    product directly. Relative vectors and additional topology leaves
    require their coordinate pullbacks. Cell strain and spin stay fixed.
    Explicit probes give products with shape (N, 3, K). A rectangular
    layout (node_index, nloc) requests all basis directions and restores
    the padded Hessian of each frame.
    """
    active, leaves = active_topology_leaves(topologies, compute_virial=False)
    n_node = graph.n_node
    count = force.shape[0]

    def products(directions: torch.Tensor) -> torch.Tensor:
        if graph.coord is not None:
            (gradient,) = _force_vjp(force, (graph.coord,), directions, create_graph)
            return -gradient.reshape(count, 3, directions.shape[0])
        edge, *other = _force_vjp(
            force, (graph.edge_vec, *leaves), directions, create_graph
        )
        values, _, _ = edge_force_virial(
            edge.to(force.dtype),
            graph.edge_vec,
            graph.edge_index,
            graph.edge_mask,
            n_node,
            node_capacity=count,
            compute_virial=False,
            ignore_self_force=graph.selection is not None,
        )
        if active:
            values, _, _ = topology_force_virial(
                active, other, n_node, count, compute_virial=False, force=values
            )
        return values.reshape(count, 3, directions.shape[0])

    if probes is not None:
        return products(probes.movedim(-1, 0))
    assert layout is not None
    node_index, nloc = layout
    nf = n_node.shape[0]
    width = 3 * nloc
    if width == 0:
        return force.reshape(-1)[:0].reshape(nf, 0, 0)
    blocks = [
        products(directions)
        for directions in hessian_directions(node_index % nloc, nloc, force.dtype)
    ]
    basis = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=-1)
    return assemble_hessian(basis, node_index, nf, nloc)


def assemble_hessian(
    products: torch.Tensor,
    node_index: torch.Tensor,
    nf: int,
    nloc: int,
) -> torch.Tensor:
    """Restore the two local Cartesian axes of a batch of basis products.

    The last axis of products with shape (N, 3, 3 * nloc) enumerates the
    force components. The first two axes are compact coordinates, so only
    the coordinate axis needs a scatter. The output has force rows and
    coordinate columns with shape (nf, 3 * nloc, 3 * nloc).
    """
    padded = expand_node_values(products, node_index, nf * nloc)
    return padded.reshape(nf, 3 * nloc, 3 * nloc).transpose(-1, -2)
