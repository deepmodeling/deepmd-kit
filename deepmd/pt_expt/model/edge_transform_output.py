# SPDX-License-Identifier: LGPL-3.0-or-later
"""Forces and virials from the geometry leaves of a graph energy.

The array scatters are shared with dpmodel. One backward pass differentiates
the energy with respect to every geometry leaf. Molecular and multihop
atomic virials also require three projections of the atomic energies.
"""

import dataclasses
from collections.abc import (
    Callable,
    Iterator,
    Sequence,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel import (
    FittingOutputDef,
    get_deriv_name,
    get_hessian_name,
    get_reduce_name,
)
from deepmd.dpmodel.neighbor.graph import (
    KGrid,
    MeshGrid,
    NeighborGraph,
    NeighborSelection,
    PairGraph,
    edge_force_virial,
    expand_node_values,
    frame_id_from_n_node,
    node_ownership_mask,
    node_validity_mask,
    pair_force_virial,
    segment_sum,
)
from deepmd.dpmodel.output_def import (
    get_deriv_name_mag,
)
from deepmd.pt_expt.kernels.edge_force_virial import (
    edge_force_virial as fused_edge_force_virial,
)
from deepmd.pt_expt.kernels.edge_force_virial import (
    frame_scalar_sum,
    frame_scalar_sum_available,
)
from deepmd.pt_expt.kernels.edge_force_virial import (
    op_available as fused_scatter_available,
)
from deepmd.pt_expt.kernels.utils import (
    fused_operators_enabled,
    triton_infer_level,
    use_cutile_infer,
)
from deepmd.pt_expt.model.coordinate_virial import (
    CoordinateVirial,
    coordinate_force_virial,
)
from deepmd.pt_expt.runtime import (
    env,
)


def releaf_topologies(
    topologies: dict[str, PairGraph | KGrid | MeshGrid],
) -> dict[str, PairGraph | KGrid | MeshGrid]:
    """Make the geometry fields of every topology autograd leaves.

    The leaves are made from the inputs of a traced graph lower, so that the
    backward roots at its inputs: a leaf created inside a ``make_fx`` trace
    has a NaN gradient under inductor.
    """
    return {
        name: dataclasses.replace(
            topology,
            **{
                leaf: getattr(topology, leaf).detach().requires_grad_(True)
                for leaf in topology.LEAVES
            },
        )
        for name, topology in topologies.items()
    }


def _cell_force_virial(
    g_coord: torch.Tensor,
    g_strain: torch.Tensor | None,
    coord: torch.Tensor,
    n_node: torch.Tensor,
    n_local: torch.Tensor | None,
    node_mask: torch.Tensor | None,
    do_atomic_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Force and virial of a reciprocal-space energy from its geometry leaves.

    The gradient with respect to the node positions is the negative force,
    and that with respect to the zero strain of every frame the negative
    virial. Each valid owned node takes ``F_i (x) r_i``, the force index
    first as for the edge virial. These nodes share the remaining cell
    contribution evenly so that their atomic virials sum to the frame virial.

    Parameters
    ----------
    g_coord
        (N, 3) gradient of the energy with respect to the positions.
    g_strain
        (nf, 3, 3) gradient of the energy with respect to the strain, or
        ``None`` for a coordinate-only derivative.
    coord
        (N, 3) node positions.
    n_node
        (nf,) per-frame node counts.
    n_local
        (nf,) per-frame owned node counts, or ``None`` when every node is
        owned.
    node_mask
        (N,) mask of nodes included in the reciprocal sum, or ``None``
        when all owned nodes participate.
    do_atomic_virial
        Whether to return the per-node virial.

    Returns
    -------
    force
        (N, 3) per-node force.
    atom_virial
        (N, 3, 3) per-node virial, or ``None``.
    virial
        (nf, 3, 3) per-frame virial, or ``None``.
    """
    force = -g_coord
    if g_strain is None:
        return force, None, None
    virial = -g_strain
    if not do_atomic_virial:
        return force, None, virial
    n_total = force.shape[0]
    frame_id = frame_id_from_n_node(n_node, n_total)
    if n_local is None:
        owned = node_validity_mask(n_node, n_total)
        count = n_node
    else:
        owned = node_ownership_mask(n_node, n_local, n_total, frame_id=frame_id)
        count = n_local
    if node_mask is not None:
        owned = owned & node_mask.bool()
        count = segment_sum(owned.to(n_node.dtype), frame_id, n_node.shape[0])
    # A zero force cannot suppress a nonfinite position in the outer product.
    coord = torch.where(owned[:, None], coord, 0.0)
    atom_virial = force[:, :, None] * coord.to(force.dtype)[:, None, :]
    remainder = virial - segment_sum(atom_virial, frame_id, n_node.shape[0])
    share = owned.to(force.dtype) / count.to(force.dtype).clamp_min(1)[frame_id]
    atom_virial = atom_virial + remainder[frame_id] * share[:, None, None]
    return force, atom_virial, virial


def topology_force_virial(
    topologies: Sequence[PairGraph | KGrid | MeshGrid],
    g_leaves: Sequence[torch.Tensor],
    n_node: torch.Tensor,
    node_capacity: int,
    *,
    n_local: torch.Tensor | None = None,
    node_mask: torch.Tensor | None = None,
    compute_virial: bool = True,
    do_atomic_virial: bool = False,
    force: torch.Tensor | None = None,
    atom_virial: torch.Tensor | None = None,
    virial: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Accumulate topology pullbacks in leaf order, optionally onto local forces."""
    gradients = iter(g_leaves)
    for topology in topologies:
        if isinstance(topology, PairGraph):
            leaf_force, leaf_atom_virial, leaf_virial = pair_force_virial(
                next(gradients),
                topology.vec,
                topology.index,
                topology.mask,
                n_node,
                node_capacity=node_capacity,
                compute_virial=compute_virial,
            )
        else:
            leaf_force, leaf_atom_virial, leaf_virial = _cell_force_virial(
                next(gradients),
                next(gradients) if compute_virial else None,
                topology.coord,
                n_node,
                n_local,
                node_mask,
                do_atomic_virial,
            )
        if force is None:
            force, atom_virial, virial = leaf_force, leaf_atom_virial, leaf_virial
            continue
        force = force + leaf_force.to(force.dtype)
        if compute_virial:
            assert virial is not None and leaf_virial is not None
            virial = virial + leaf_virial.to(virial.dtype)
        if do_atomic_virial:
            assert atom_virial is not None and leaf_atom_virial is not None
            atom_virial = atom_virial + leaf_atom_virial.to(atom_virial.dtype)
    assert force is not None
    return force, atom_virial if do_atomic_virial else None, virial


def active_topology_leaves(
    topologies: Sequence[PairGraph | KGrid | MeshGrid],
    *,
    compute_virial: bool,
) -> tuple[tuple[PairGraph | KGrid | MeshGrid, ...], tuple[torch.Tensor, ...]]:
    """Select topologies with explicit geometry derivatives and their leaves.

    A PME mesh without spectral modes contributes only its self correction,
    which has no explicit coordinate or cell derivative; its dependence on
    the fitted sources remains in the descriptor and edge pullbacks.
    """
    active = tuple(
        topology
        for topology in topologies
        if not isinstance(topology, MeshGrid) or topology.has_spectral_modes()
    )
    leaves = tuple(
        getattr(topology, name)
        for topology in active
        for name in topology.LEAVES
        if compute_virial or name != "strain"
    )
    return active, leaves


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


def cartesian_hessian(
    force: torch.Tensor,
    coord: torch.Tensor,
    *,
    create_graph: bool,
    mapping: torch.Tensor | None = None,
    nloc: int | None = None,
) -> torch.Tensor:
    """Compute the Hessian from a Cartesian force at fixed cell.

    Parameters
    ----------
    force
        Differentiable forces with shape (nf, nall, 3).
    coord
        Coordinates on the force tape with shape (nf, nall, 3) or
        (nf, 3 * nall).
    create_graph
        Retain the mixed parameter derivatives needed for training.
    mapping
        Local owners of extended positions with shape (nf, nall). Omit
        when the coordinates and forces already use the local atom axis.
    nloc
        Number of local atoms per frame when mapping is present.

    Returns
    -------
    torch.Tensor
        Negative force Jacobian with shape (nf, 3 * nloc, 3 * nloc).
    """
    nf, nall = force.shape[:2]
    if mapping is None:
        nloc = nall
        slots = torch.arange(nloc, dtype=torch.int64, device=force.device).expand(
            nf, -1
        )
    else:
        assert nloc is not None
        slots = mapping
    width = 3 * nloc
    if width == 0:
        return force.reshape(-1)[:0].reshape(nf, 0, 0)
    flat = force.reshape(-1, 3)
    blocks = []
    for directions in hessian_directions(slots, nloc, force.dtype):
        (gradient,) = _force_vjp(flat, (coord,), directions, create_graph)
        gradient = gradient.reshape(nf, nall, 3 * directions.shape[0])
        if mapping is not None:
            local = gradient.new_zeros((nf, nloc, gradient.shape[2]))
            gradient = local.scatter_add(
                1, mapping[..., None].expand_as(gradient), gradient
            )
        blocks.append(-gradient.reshape(nf, width, directions.shape[0]))
    return torch.cat(blocks, dim=-1).transpose(-1, -2)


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
    return assemble_hessian(torch.cat(blocks, dim=-1), node_index, nf, nloc)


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


def edge_energy_deriv(
    energy: torch.Tensor,
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    n_node: torch.Tensor,
    destination_order: torch.Tensor | None = None,
    destination_row_ptr: torch.Tensor | None = None,
    source_order: torch.Tensor | None = None,
    source_row_ptr: torch.Tensor | None = None,
    node_capacity: int | None = None,
    *,
    destination_sorted: bool = False,
    compute_virial: bool = True,
    do_atomic_virial: bool = False,
    create_graph: bool = False,
    force_precision: torch.dtype | None = None,
    topologies: Sequence[PairGraph | KGrid | MeshGrid] = (),
    n_local: torch.Tensor | None = None,
    node_mask: torch.Tensor | None = None,
    spin_leaf: torch.Tensor | None = None,
    project: Callable[[torch.Tensor], torch.Tensor] | None = None,
    selection: NeighborSelection | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return force, optional atomic and frame virials, and the optional spin gradient.

    A single backward pass gives g_e = dE/d(edge_vec). Full-neighborhood
    inference can fuse the force and virial scatters on CSR inputs. Ranked
    graphs use the shared array implementation to distinguish the force
    and strain contributions of periodic images of the same atom.

    ``g_e`` is the gradient with respect to the fp64 ``edge_vec`` leaf, but the
    descriptor and fitting compute -- hence g_e's numerical content -- are in
    the model precision (fp32 for an fp32 model). For inference, scattering the
    force / virial in that ``force_precision`` rather than the fp64 leaf dtype
    halves the atomic-scatter traffic at no accuracy cost: the per-node force is
    a small neighbor sum and the per-frame virial uses a hierarchical block
    reduction. A retained graph (training / double backward) keeps the fp64 leaf
    dtype so training numerics are unchanged.

    The same backward differentiates the energy with respect to the geometry
    leaves of every topology in ``topologies``, and their pullbacks are summed
    in: the energy reaches the coordinates through all its geometry leaves, so
    its complete force and virial are the sum of their pullbacks. The pair
    vectors of a pair topology are pulled back by the shared
    pair_force_virial scatter; a reciprocal-space topology carries the node
    positions, whose gradient is its force, and a zero strain, whose gradient
    is its negative virial (see :func:`_cell_force_virial`). The native-spin
    leaf ``spin_leaf`` is differentiated by the same backward too.

    Parameters
    ----------
    energy
        the reduced per-frame energy to differentiate. ``(nf,)`` (or scalar).
    edge_vec
        (E, 3) per-edge displacement; the autograd leaf of ``energy``.
    edge_index
        (2, E) ``[src, dst]`` edge endpoints.
    edge_mask
        (E,) valid-edge mask.
    n_node
        (nf,) per-frame node counts.
    destination_order, source_order
        Destination/source-grouped edge permutations. The destination
        permutation may be omitted for destination-major edges.
    destination_row_ptr, source_row_ptr
        (N + 1,) destination/source CSR offsets.
    destination_sorted
        Whether the payload is already destination-major. CSR kernels
        receive an empty permutation and index the rows directly without
        materializing the identity.
    node_capacity
        Static node-axis size ``N``.  ``None`` (eager default) falls back to
        ``int(n_node.sum())``.  Pass a static value (e.g. ``atype.shape[0]``)
        to keep this function trace-safe under ``make_fx``/``torch.export``.
    compute_virial
        Whether to differentiate cell strain and assemble virials.
    do_atomic_virial
        whether to materialize the per-atom virial (else ``None`` is returned).
    create_graph
        whether the backward retains a graph (training, for second-order grad).
    topologies
        Topologies on the same node axis whose ``LEAVES`` are further
        autograd leaves of ``energy``.
    n_local
        (nf,) per-frame owned node counts, or ``None`` when every node is
        owned.
    node_mask
        (N,) mask selecting the owned nodes that share the cell virial.
    spin_leaf
        (N, 3) per-node native-spin autograd leaf of ``energy``, or ``None``.
    project
        Optional zero-sum redistribution of the atomic virial.
    selection
        Physical geometry for a distance-ranked neighborhood.

    Returns
    -------
    force
        (N, 3) per-node force.
    atom_virial
        (N, 3, 3) per-node virial when ``do_atomic_virial`` else ``None``.
    virial
        (nf, 3, 3) per-frame virial when ``compute_virial`` else ``None``.
    spin_grad
        (N, 3) gradient of ``energy`` with respect to ``spin_leaf``, or
        ``None`` without it.
    """
    if do_atomic_virial and not compute_virial:
        raise ValueError("Atomic virials require compute_virial=True")
    topologies, leaves = active_topology_leaves(
        topologies, compute_virial=compute_virial
    )
    spin_leaves = () if spin_leaf is None else (spin_leaf,)
    g_e, *g_leaves = torch.autograd.grad(
        energy.sum() if energy.dim() else energy,
        (edge_vec, *leaves, *spin_leaves),
        create_graph=create_graph,
        retain_graph=True,
    )
    g_spin = g_leaves.pop() if spin_leaf is not None else None
    virial_precision = None
    if selection is not None:
        if selection.displacements is not None:
            edge_vec = selection.displacements
            g_e = g_e.to(edge_vec.dtype)
            force_precision = edge_vec.dtype
        virial_precision = env.GLOBAL_PT_ENER_FLOAT_PRECISION
    correction = project(g_e) if do_atomic_virial and project is not None else None
    if (
        force_precision is not None
        and not create_graph
        and g_e.dtype != force_precision
    ):
        g_e = g_e.to(force_precision)
        if compute_virial:
            edge_vec = edge_vec.to(force_precision)
    # Fused CSR kernels use the same gradient and dtype for both reductions.
    # Ranked graphs omit same-owner edges from forces but keep their virials.
    use_csr = (
        compute_virial
        and not create_graph
        and selection is None
        and (destination_order is not None or destination_sorted)
        and destination_row_ptr is not None
        and source_order is not None
        and source_row_ptr is not None
    )
    if use_csr and destination_sorted:
        destination_order = edge_index.new_empty(0)
    use_cutile_assembly = use_csr and g_e.is_cuda and use_cutile_infer()
    if use_csr and fused_operators_enabled() and fused_scatter_available():
        n_cap = node_capacity if node_capacity is not None else int(n_node.sum())
        force, atom_virial, virial, _ = fused_edge_force_virial(
            g_e,
            edge_vec,
            edge_index,
            edge_mask,
            destination_order,
            destination_row_ptr,
            source_order,
            source_row_ptr,
            n_node,
            edge_vec.new_empty(0),
            n_cap,
            do_atomic_virial,
        )
    elif use_csr and (triton_infer_level() >= 1 or use_cutile_assembly):
        # Inference: assemble force and per-atom virial with two CSR segment
        # reductions instead of three ``index_add`` scatters (which serialize
        # on colliding edges) and a materialized ``(E, 9)`` outer product. The
        # graph already owns both stable endpoint views, so no topology sort is
        # repeated here.
        if use_cutile_assembly:
            from deepmd.pt_expt.kernels.cutile.sezm.force_assembly import (
                edge_force_assembly,
            )
        else:
            from deepmd.pt_expt.kernels.triton.sezm.force_assembly import (
                edge_force_assembly,
            )

        g = torch.where(edge_mask[:, None], g_e, torch.zeros_like(g_e))
        force, atom_virial_flat = edge_force_assembly(
            g.contiguous(),
            edge_vec.detach().contiguous(),
            destination_order,
            destination_row_ptr,
            source_order,
            source_row_ptr,
        )
        atom_virial = atom_virial_flat.reshape(-1, 3, 3)
        n_cap = node_capacity if node_capacity is not None else force.shape[0]
        frame_id = frame_id_from_n_node(n_node, n_cap)
        virial = segment_sum(atom_virial, frame_id, n_node.shape[0])
    else:
        force, atom_virial, virial = edge_force_virial(
            g_e,
            edge_vec,
            edge_index,
            edge_mask,
            n_node,
            node_capacity=node_capacity,
            compute_virial=compute_virial,
            virial_precision=virial_precision,
            ignore_self_force=selection is not None,
        )
    if correction is not None:
        assert atom_virial is not None
        atom_virial = atom_virial + correction.to(atom_virial.dtype)
    if topologies:
        force, atom_virial, virial = topology_force_virial(
            topologies,
            g_leaves,
            n_node,
            force.shape[0],
            n_local=n_local,
            node_mask=node_mask,
            compute_virial=compute_virial,
            do_atomic_virial=do_atomic_virial,
            force=force,
            atom_virial=atom_virial,
            virial=virial,
        )
    return force, (atom_virial if do_atomic_virial else None), virial, g_spin


def reduce_atomic_outputs(
    fit_ret: dict[str, torch.Tensor],
    fit_output_def: FittingOutputDef,
    n_node: torch.Tensor,
    *,
    mask: torch.Tensor | None,
    node_capacity: int,
    n_local: torch.Tensor | None = None,
    create_graph: bool = True,
) -> dict[str, torch.Tensor]:
    """Reduce calibrated atom values over the valid nodes of each frame."""
    N = node_capacity
    redu_prec = env.GLOBAL_PT_ENER_FLOAT_PRECISION
    # Keep ``nf`` as a (possibly symbolic) shape value: under symbolic make_fx /
    # torch.export ``n_node`` dim-0 is the dynamic frame axis, and ``int()`` on a
    # SymInt SPECIALIZES it -- baking the trace-time frame count into every
    # per-frame reduction (energy_redu / virial) and breaking multi-frame infer.
    nf = n_node.shape[0]
    # A scalar frame reduction has a native segmented implementation on both
    # CPU and CUDA. It avoids the fully contended single-slot ``index_add``
    # that Torch 2.11 cannot lower for a dynamic node axis. The registered
    # autograd rule broadcasts each frame cotangent back to its node span, so
    # the subsequent energy-to-edge differentiation remains unchanged.
    use_frame_scalar_sum = (
        not create_graph and fused_operators_enabled() and frame_scalar_sum_available()
    )
    frame_id: torch.Tensor | None = None

    def reduce_by_frame(data: torch.Tensor) -> torch.Tensor:
        nonlocal frame_id
        scalar = data.ndim == 1 or (data.ndim == 2 and data.shape[1] == 1)
        if use_frame_scalar_sum and scalar:
            reduced = frame_scalar_sum(data.reshape(N, 1).contiguous(), n_node)
            return reduced.reshape(nf, *data.shape[1:])
        if frame_id is None:
            frame_id = frame_id_from_n_node(n_node, n_total=N)
        return segment_sum(data, frame_id, nf)

    # Each rank differentiates only its owned terms. Intensive outputs
    # additionally exclude virtual, padded and type-excluded nodes from both
    # the numerator and the count, independent of the readout precision.
    owned = None
    if n_local is not None:
        frame_id = frame_id_from_n_node(n_node, n_total=N)
        owned = node_ownership_mask(n_node, n_local, N, frame_id=frame_id)
    valid = None
    count = None
    model_ret = dict(fit_ret)
    for kk, vv in fit_ret.items():
        vdef = fit_output_def[kk]
        if not vdef.reducible:
            continue
        if vdef.intensive and count is None:
            valid = node_validity_mask(n_node, N) if owned is None else owned
            if mask is None:
                count = (n_node if n_local is None else n_local).to(redu_prec)
            else:
                valid = valid & mask.bool()
                count = reduce_by_frame(valid.to(redu_prec))
            count = count.clamp_min(1)
        values = vv.to(redu_prec)
        keep = valid if vdef.intensive else owned
        trailing = (1,) * (values.ndim - 1)
        if keep is not None:
            values = torch.where(keep.reshape((N, *trailing)), values, 0.0)
        total = reduce_by_frame(values)
        if vdef.intensive:
            assert count is not None
            total = total / count.reshape((nf, *trailing))
        model_ret[get_reduce_name(kk)] = total
    return model_ret


def fit_output_to_model_output_graph(
    fit_ret: dict[str, torch.Tensor],
    fit_output_def: FittingOutputDef,
    graph: NeighborGraph,
    do_atomic_virial: bool = False,
    create_graph: bool = True,
    mask: torch.Tensor | None = None,
    node_capacity: int | None = None,
    n_local: torch.Tensor | None = None,
    force_precision: torch.dtype | None = None,
    spin_leaf: torch.Tensor | None = None,
    topologies: dict[str, PairGraph | KGrid | MeshGrid] | None = None,
    *,
    compute_force: bool = True,
    compute_virial: bool = True,
    hvp_probes: torch.Tensor | None = None,
    hessian_layout: tuple[torch.Tensor, int] | None = None,
    coordinate_virial: CoordinateVirial | None = None,
) -> dict[str, torch.Tensor]:
    """Graph analogue of the dense pt_expt ``fit_output_to_model_output``.

    OUTPUT-AGNOSTIC: reduces EVERY reducible fitting output (cast to energy
    precision, summed/averaged per frame via ``segment_sum`` over ``frame_id``)
    and, for every reducible + ``r_differentiable`` output, assembles
    per-component force and virials from the graph geometry.

    All per-atom outputs stay FLAT with leading dimension ``N = sum(n_node)``:
    ``<var>`` is ``(N, *shape)``, ``<var>_derv_r`` is ``(N, *shape, 3)``,
    ``<var>_derv_c`` is ``(N, *shape, 9)``.  Per-frame reductions have leading
    dimension ``nf``: ``<var>_redu`` is ``(nf, *shape)``,
    ``<var>_derv_c_redu`` is ``(nf, *shape, 9)``.

    Parameters
    ----------
    fit_ret
        Raw flat fitting output, ``(N, *shape)`` per key (``N = sum(n_node)``).
    fit_output_def
        The fitting output definition.
    graph
        The geometry leaf of ``fit_ret`` is ``coord`` for complete molecules
        and ``edge_vec`` for edge-based models. ``n_node`` defines the frame
        of each node.
    do_atomic_virial
        Whether to also assemble the per-atom virial ``<var>_derv_c``.
    create_graph
        Whether the backward retains a graph (training).
    mask
        (N,) flat node mask for intensive reductions and atomic cell virials.
    node_capacity
        Authoritative node-axis size ``N`` = the scatter bound for the
        per-node force/atom-virial assembly. Pass the INPUT ``atype.shape[0]``
        (the pristine node-axis symbol that ``edge_index`` indexes into by
        construction); ``None`` falls back to the descriptor/fitting output's
        ``fit_ret.shape[0]`` (value-equal). This makes the scatter bound the
        input node axis rather than a re-derived shape -- hardening; the actual
        CUDA out-of-bounds device-assert is prevented by the index clamp in
        :func:`~deepmd.dpmodel.neighbor.graph.derivatives.edge_force_virial`.
    n_local
        ``(nf,)`` per-frame OWNED node counts for multi-rank ghost exclusion
        (owned-prefix layout, see
        :func:`~deepmd.dpmodel.neighbor.graph.node_ownership_mask`).
        When given, every reducible per-node value is masked to zero on ghost
        rows (index ``>= n_local[frame]``) BEFORE the per-frame
        ``segment_sum`` -- each ghost atom is owned (and counted) on another
        rank, so it must not double-count into THIS rank's differentiated
        energy. Critically, the mask is applied BEFORE ``edge_energy_deriv``
        differentiates the reduced value, so ``grad(energy, edge_vec)`` (and
        therefore force/virial/atom-virial) only carries owned-energy terms.
        The per-node output (``<var>``) itself stays FULL/unmasked (the C++
        caller slices owned rows itself; ghost partial forces are
        reverse-commed by LAMMPS). Defaults to ``graph.n_local``, which
        is ``None`` when all nodes are local.
    force_precision
        Compute precision (model dtype) in which to assemble the force / virial
        during inference, decoupled from the fp64 ``edge_vec`` leaf; see
        :func:`edge_energy_deriv`. ``None`` keeps the leaf dtype.
    spin_leaf
        Per-node native spin autograd leaf, flat ``(N, 3)``, or ``None``. When
        given, every ``r_differentiable`` reducible output additionally emits
        ``<var>_derv_r_mag = -d<var>_redu/dspin`` (``(N, *shape, 3)``), from
        the backward that differentiates it with respect to ``edge_vec``.
        ``None`` (default): no mag output.
    topologies
        Topologies read by the atomic model, by name. Their geometry leaves
        are autograd leaves of ``fit_ret`` next to ``graph.edge_vec``; force
        and virial include their pullbacks (see :func:`edge_energy_deriv`).
    compute_force
        Whether to return Cartesian forces.
    compute_virial
        Whether to compute and return cell derivatives.
    hvp_probes
        Cartesian directions with shape (N, 3, K) for scalar energy.
    hessian_layout
        Compact-to-rectangular indices and padded width for a full Hessian.
    coordinate_virial
        Projection of edge virials onto the atomic energy centers.

    Returns
    -------
    model_ret
        ``fit_ret`` plus, for each reducible key, the per-frame reduction
        ``<var>_redu`` ``(nf, *shape)`` and -- for ``r_differentiable`` keys --
        the FLAT per-atom force ``<var>_derv_r`` ``(N, *shape, 3)``. Cell
        derivatives include ``<var>_derv_c_redu`` ``(nf, *shape, 9)`` when
        ``compute_virial`` and ``<var>_derv_c`` ``(N, *shape, 9)`` when
        ``do_atomic_virial``.
    """
    edge_vec = graph.edge_vec
    edge_index = graph.edge_index
    edge_mask = graph.edge_mask
    n_node = graph.n_node
    nf = n_node.shape[0]
    # Derive N from the fitting output's leading shape rather than int(n_node.sum()).
    # shape attributes are always static Python ints (or SymInts in symbolic-mode
    # tracing) and are trace-safe; reading a tensor VALUE via int() is not.
    N = (
        node_capacity
        if node_capacity is not None
        else next(iter(fit_ret.values())).shape[0]
    )
    if n_local is None:
        n_local = graph.n_local
    geometry = () if topologies is None else tuple(topologies.values())
    # A force is an intermediate of either second derivative. Only
    # training retains the mixed derivatives of the final predictions.
    force_graph = create_graph or hvp_probes is not None or hessian_layout is not None
    model_ret = reduce_atomic_outputs(
        fit_ret,
        fit_output_def,
        n_node,
        mask=mask,
        node_capacity=N,
        n_local=n_local,
        create_graph=force_graph,
    )
    for kk in fit_ret:
        vdef = fit_output_def[kk]
        if not vdef.reducible:
            continue
        kk_redu = get_reduce_name(kk)
        shap = vdef.shape
        if not vdef.r_differentiable or not (
            compute_force or compute_virial or spin_leaf is not None
        ):
            continue
        kk_derv_r, kk_derv_c = get_deriv_name(kk)
        size = 1
        for ii in shap:
            size *= ii
        # split the reduced output into ``size`` per-frame scalar components.
        svv = model_ret[kk_redu].reshape(nf, size)
        atomic_virial = do_atomic_virial and vdef.c_differentiable
        ff_list: list[torch.Tensor] = []
        av_list: list[torch.Tensor] = []
        vir_list: list[torch.Tensor] = []
        mag_list: list[torch.Tensor] = []
        hessians: list[torch.Tensor] = []
        for c in range(size):
            if not compute_force and not compute_virial:
                # A magnetic-only loss differentiates moments at fixed geometry.
                assert spin_leaf is not None
                (g_s,) = torch.autograd.grad(
                    svv[:, c].sum(),
                    spin_leaf,
                    create_graph=create_graph,
                    retain_graph=True,
                )
                mag_list.append((-g_s).reshape(N, 1, 3))
                continue
            if graph.coord is not None:
                force, atom_vir, vir = coordinate_force_virial(
                    svv[:, c],
                    graph.coord,
                    n_node,
                    atomic=fit_ret[kk].reshape(N, size)[:, c]
                    if atomic_virial
                    else None,
                    compute_virial=compute_virial,
                    create_graph=force_graph,
                )
                g_s = None
            else:
                force, atom_vir, vir, g_s = edge_energy_deriv(
                    svv[:, c],
                    edge_vec,
                    edge_index,
                    edge_mask,
                    n_node,
                    graph.destination_order,
                    graph.destination_row_ptr,
                    graph.source_order,
                    graph.source_row_ptr,
                    node_capacity=N,
                    destination_sorted=graph.destination_sorted,
                    compute_virial=compute_virial,
                    do_atomic_virial=atomic_virial,
                    create_graph=force_graph,
                    force_precision=force_precision if not force_graph else None,
                    topologies=geometry,
                    n_local=n_local,
                    node_mask=mask,
                    spin_leaf=spin_leaf,
                    selection=graph.selection,
                    project=coordinate_virial.component(
                        graph,
                        fit_ret[kk],
                        c,
                        intensive=vdef.intensive,
                        create_graph=force_graph,
                        n_local=n_local,
                    )
                    if atomic_virial and coordinate_virial is not None
                    else None,
                )
            # force (N, 3) -> (N, 1, 3)  [flat; caller unravels at I/O boundary]
            if compute_force:
                ff_list.append(force.reshape(N, 1, 3))
            if hvp_probes is not None and kk == "energy":
                if size != 1:
                    raise ValueError("Hessian-vector products require scalar energy")
                model_ret["hvp"] = graph_hessian_products(
                    force,
                    graph,
                    geometry,
                    create_graph=create_graph,
                    probes=hvp_probes,
                )
            if hessian_layout is not None and (vdef.r_hessian or kk == "energy"):
                hessians.append(
                    graph_hessian_products(
                        force,
                        graph,
                        geometry,
                        create_graph=create_graph,
                        layout=hessian_layout,
                    )
                )
            if vdef.c_differentiable and compute_virial:
                assert vir is not None
                # virial (nf, 3, 3) -> (nf, 1, 9)
                vir_list.append(vir.reshape(nf, 1, 9))
                if do_atomic_virial:
                    assert atom_vir is not None
                    # atom_virial (N, 3, 3) -> (N, 1, 9)  [flat]
                    av_list.append(atom_vir.reshape(N, 1, 9))
            if g_s is not None:
                # force_mag (N, 3) -> (N, 1, 3)  [flat; caller unravels]
                mag_list.append((-g_s).reshape(N, 1, 3))
        # (N, size, 3) -> (N, *shape, 3)
        if compute_force:
            model_ret[kk_derv_r] = torch.cat(ff_list, dim=-2).reshape([N, *shap, 3])
        if hessians:
            width = hessians[0].shape[-1]
            model_ret[get_hessian_name(kk)] = torch.stack(hessians, dim=1).reshape(
                nf, *shap, width, width
            )
        if spin_leaf is not None:
            kk_derv_r_mag, _ = get_deriv_name_mag(kk)
            model_ret[kk_derv_r_mag] = torch.cat(mag_list, dim=-2).reshape(
                [N, *shap, 3]
            )
        if vdef.c_differentiable and compute_virial:
            # (nf, size, 9) -> (nf, *shape, 9)
            model_ret[kk_derv_c + "_redu"] = torch.cat(vir_list, dim=-2).reshape(
                [nf, *shap, 9]
            )
            if do_atomic_virial:
                # (N, size, 9) -> (N, *shape, 9)
                model_ret[kk_derv_c] = torch.cat(av_list, dim=-2).reshape([N, *shap, 9])
    return model_ret
