# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cartesian Hessians and their products through all active geometry leaves."""

from collections.abc import (
    Callable,
    Sequence,
)

import torch
from torch._subclasses.fake_tensor import (
    is_fake,
)
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    expand_node_values,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    PairGraph,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    KGrid,
    MeshGrid,
)
from deepmd.execution.response.edges import (
    edge_force_virial,
)
from deepmd.execution.response.topology import (
    active_topology_leaves,
    topology_force_virial,
)


def force_vjp(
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
    if (
        torch.compiler.is_compiling()
        or isinstance(directions.shape[0], torch.SymInt)
        or get_proxy_mode() is not None
        or is_fake(directions)
    ):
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
            (gradient,) = force_vjp(force, (graph.coord,), directions, create_graph)
            return -gradient.reshape(count, 3, directions.shape[0])
        edge, *other = force_vjp(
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
    return assemble_hessian(
        products, node_index, nf, nloc, force.dtype, create_graph=create_graph
    )


def physical_hessians(
    matrix: torch.Tensor, types: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Select real Cartesian rows and columns, preserving atom order per frame."""
    if rows.numel() == types.numel():
        return matrix
    counts = (types >= 0).sum(dim=1).tolist()
    xyz = torch.arange(3, dtype=rows.dtype, device=types.device)
    components = (rows % types.shape[1])[:, None] * 3 + xyz
    blocks = tuple(
        block.index_select(0, index.flatten()).index_select(1, index.flatten())
        for block, index in zip(matrix.unbind(), components.split(counts), strict=True)
    )
    return torch.stack(blocks) if min(counts) == max(counts) else blocks


def assemble_hessian(
    project: Callable[[torch.Tensor], torch.Tensor],
    node_index: torch.Tensor,
    nf: int,
    nloc: int,
    dtype: torch.dtype,
    *,
    create_graph: bool,
    split: bool = True,
    pad: bool = False,
) -> torch.Tensor:
    """Project Cartesian directions and restore force rows and coordinate columns.

    Independent frames share one direction per local force component. Missing
    slots seed no force. The pullback maps a basis of shape (K, N, 3) to
    products of shape (N, 3, K) on the same compact coordinate axis. Compaction
    preserves the input order, so only a shorter axis requires a scatter.
    """
    width = 3 * nloc
    block = min(32, width) if split else width
    xyz = torch.arange(3, dtype=torch.int64, device=node_index.device)
    components = (node_index % nloc).reshape(-1, 1) * 3 + xyz

    def products(start: int) -> torch.Tensor:
        # Inductor specializes the vmap batch size. Extra directions in a
        # padded final block are identically zero and their products unused.
        end = start + block if pad else min(start + block, width)
        rows = torch.arange(start, end, dtype=torch.int64, device=node_index.device)
        directions = (rows[:, None, None] == components).to(dtype)
        return project(directions)[..., : width - start]

    count = nf * nloc
    compact = node_index.numel() != count
    if create_graph or block == width:
        # Training retains all pullbacks. Concatenation avoids a backward
        # through repeated writes to the entire Cartesian matrix.
        result = (
            products(0)
            if block == width
            else torch.cat([products(i) for i in range(0, width, block)], dim=-1)
        )
        if compact:
            result = expand_node_values(result, node_index, count)
    else:
        # Evaluation writes each block directly into the output. Its dtype
        # is the model's output precision, which can differ from the basis.
        for start in range(0, width, block):
            values = products(start)
            if start == 0:
                shape = (count, 3, width)
                result = values.new_zeros(shape) if compact else values.new_empty(shape)
            columns = result[..., start : start + block]
            if compact:
                columns.index_copy_(0, node_index, values)
            else:
                columns.copy_(values)
            del values
    return result.reshape(nf, width, width).transpose(-1, -2)
