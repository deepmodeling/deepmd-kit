# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cartesian Hessians and their products through all active geometry leaves."""

from collections.abc import (
    Callable,
    Sequence,
)
from typing import (
    TYPE_CHECKING,
)

import torch
from torch._subclasses.fake_tensor import (
    is_fake,
)
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.atomistic.cell import (
    inverse_cell,
)
from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    expand_node_values,
    frame_id_from_n_node,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    site_indices,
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
from deepmd.tensors.array_api import (
    xp_check_all,
)

if TYPE_CHECKING:
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel.composition.evaluation.computation import (
        Computation,
    )
    from deepmd.execution.geometry.batch import (
        BatchGraph,
    )


def expand_directions(
    directions: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Scatter K directions to slots without changing the identity of an atom."""
    packed = directions.new_zeros((len(directions), positions.numel() // 3, 3))
    return packed.index_copy(1, rows, directions).view(
        len(directions), *positions.shape
    )


def displaced_positions(
    positions: torch.Tensor,
    directions: torch.Tensor,
    step: float,
    original: torch.Tensor,
    rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Displace every probe in the search precision and check both input dtypes."""
    delta = step * directions.to(positions.dtype)
    minus, plus = positions - delta, positions + delta
    moving = directions != 0
    valid = torch.isfinite(minus) & torch.isfinite(plus)
    valid &= ~moving | ((minus != positions) & (plus != positions))
    if original.dtype != positions.dtype:
        # Promotion before the search must not hide a lost input displacement.
        coord = original.reshape(-1, 3)[rows]
        probe = directions.reshape(len(directions), -1, 3)[:, rows]
        left, right = coord - step * probe, coord + step * probe
        finite = torch.isfinite(left) & torch.isfinite(right)
        distinct = (probe == 0) | ((left != coord) & (right != coord))
        valid = valid.all() & (finite & distinct).all()
    xp_check_all(
        valid,
        "Expected finite, distinguishable displacements at the input precision",
    )
    return minus, plus


def _image_shifts(
    graph: NeighborGraph,
    positions: torch.Tensor,
    reciprocal: torch.Tensor,
) -> torch.Tensor:
    """Recover integer images relative to the original, unwrapped atoms."""
    source, center = graph.edge_index
    vector = graph.edge_vec
    if graph.selection is not None and graph.selection.displacements is not None:
        vector = graph.selection.displacements
    translation = vector - (positions[source] - positions[center])
    fractional = translation.double().unsqueeze(1) @ reciprocal[center]
    return fractional.squeeze(1).round().long()


def _resolved_edges(
    left: NeighborGraph,
    right: NeighborGraph,
    precision: str | None,
    directions: torch.Tensor,
    positions: tuple[torch.Tensor, torch.Tensor],
    reciprocal: torch.Tensor | None,
) -> torch.Tensor:
    """Require a change of vector for moving pairs selected on both sides."""
    source, center = torch.cat((left.edge_index, right.edge_index), dim=1).long()
    active = torch.cat((left.edge_mask, right.edge_mask))
    moving = (directions[source] != directions[center]).any(dim=-1)
    pair = torch.where(active & moving, source * len(directions) + center, -1)
    vectors = torch.cat((left.edge_vec, right.edge_vec))
    if precision is not None:
        vectors = vectors.to(get_xp_precision(torch, precision))

    # Only a common directed image can lose its relative motion to rounding.
    # Two distinct images may have identical vectors after a cell crossing.
    if reciprocal is not None and len(pair):
        shifts = torch.cat(
            [
                _image_shifts(graph, coord, reciprocal)
                for graph, coord in zip((left, right), positions, strict=True)
            ]
        )
        # Encode occupied image ranges on device, independently of node count.
        shifts = torch.where(active[:, None], shifts, 0)
        shifts = shifts - shifts.amin(dim=0)
        x, y, z = shifts.unbind(-1)
        image = (x * (y.max() + 1) + y) * (z.max() + 1) + z
        order = image.argsort()
        order = order[pair[order].argsort(stable=True)]
    else:
        order = pair.argsort()
    first, second = order[:-1], order[1:]
    opposite = (first < len(left.edge_vec)) != (second < len(left.edge_vec))
    same_pair = (pair[first] >= 0) & (pair[first] == pair[second])
    if reciprocal is not None and len(pair):
        same_pair &= (shifts[first] == shifts[second]).all(dim=-1)
    same_vector = (vectors[first] == vectors[second]).all(dim=-1)
    return ~(opposite & same_pair & same_vector).any()


@torch.no_grad()
def _resolved_geometry(
    computation: "Computation",
    left: "BatchGraph",
    right: "BatchGraph",
    direction: torch.Tensor,
    positions: tuple[torch.Tensor, torch.Tensor],
    inverse: torch.Tensor | None,
) -> torch.Tensor:
    """Compare the selected vectors at the precision of each local operation."""
    graph = left.graph
    directions = left.nodes(direction.reshape(-1, 3))
    owner = None
    if computation.site_offsets is not None:
        local = graph.n_local // 2 if graph.n_local is not None else None
        owner = site_indices(graph.n_node // 2, local, len(directions)).owner
        directions = directions[owner]
    reciprocal = None
    if inverse is not None:
        reciprocal = inverse[frame_id_from_n_node(graph.n_node, len(directions))]
        positions = tuple(
            batch.nodes(coord.reshape(-1, 3))
            for batch, coord in zip((left, right), positions, strict=True)
        )
        if owner is not None:
            positions = tuple(coord[owner] for coord in positions)
    views = computation.edge_geometry
    if views is None:
        return _resolved_edges(
            left.graph, right.graph, None, directions, positions, reciprocal
        )
    checks = [
        _resolved_edges(a, b, precision, directions, positions, reciprocal)
        for (a, precision), (b, _) in zip(
            views(left.graph, left.atype), views(right.graph, right.atype), strict=True
        )
    ]
    if not checks:
        return direction.new_ones((), dtype=torch.bool)
    return torch.stack(checks).all()


def force_difference(
    force_at: Callable[[torch.Tensor, "list[BatchGraph]"], torch.Tensor],
    displaced: tuple[torch.Tensor, torch.Tensor],
    directions: torch.Tensor,
    step: float,
    computation: "Computation",
    frames: "AtomicFrames",
    geometries: "list[BatchGraph] | None",
) -> torch.Tensor:
    """Project the Hessian by negative centered differences of physical forces."""
    minus, plus = displaced
    inverse = None
    if computation.neighborhood is not None and frames.pbc:
        inverse = inverse_cell(frames.cell.detach().double())
    products, checks = [], []
    for left, right, direction in zip(minus, plus, directions, strict=True):
        sides = []
        products.append((force_at(left, sides) - force_at(right, sides)) / (2 * step))
        if sides:
            checks.append(
                _resolved_geometry(
                    computation, *sides, direction, (left, right), inverse
                )
            )
            if geometries is not None:
                geometries.extend(sides)
    if checks:
        xp_check_all(
            torch.stack(checks),
            "Increase the force-difference step to resolve relative displacements "
            "at the working geometry precision",
        )
    return torch.stack(products, dim=-1)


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
