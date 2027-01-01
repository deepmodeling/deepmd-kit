# SPDX-License-Identifier: LGPL-3.0-or-later
"""Forces and virials from the geometry leaves of a graph energy.

For a displacement ``r_src - r_dst`` with energy gradient ``g``, the force
contributions are ``-g`` on the source and ``+g`` on the destination.
The virial is the negative outer product of the gradient and displacement.

One backward pass differentiates the energy with respect to every geometry
leaf. Molecular and multihop atomic virials also require three projections
of the atomic energies.
"""

from __future__ import (
    annotations,
)

import dataclasses
from typing import (
    TYPE_CHECKING,
)

import array_api_compat
import torch

from deepmd.dpmodel.composition.evaluation.reduction import (
    reduce_atomic_outputs,
)
from deepmd.dpmodel.definition.precision import (
    energy_dtype,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
    get_deriv_name,
    get_deriv_name_mag,
    get_hessian_name,
    get_reduce_name,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    frame_id_from_n_node,
)
from deepmd.execution.compile.fx import (
    stop_gradient,
)
from deepmd.execution.kernels.graph.force_virial import (
    try_csr_force_virial,
)
from deepmd.execution.kernels.graph.frame_sum import (
    frame_scalar_sum,
    frame_scalar_sum_available,
)
from deepmd.execution.kernels.matching.composition import (
    fused_operators_enabled,
)
from deepmd.tensors.segments import (
    segment_sum,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from deepmd.dpmodel.neighbor.topology.all_pairs import (
        PairGraph,
    )
    from deepmd.dpmodel.neighbor.topology.reciprocal import (
        KGrid,
        MeshGrid,
    )
    from deepmd.execution.response.virial import (
        CoordinateVirial,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


def edge_force_virial(
    g_e: Array,
    edge_vec: Array,
    edge_index: Array,
    edge_mask: Array,
    n_node: Array,
    node_capacity: int | None = None,
    *,
    compute_virial: bool = True,
    virial_precision: object | None = None,
) -> tuple[Array, Array | None, Array | None]:
    """Compute forces and virials from directed edge gradients.

    Assign each edge virial to its source atom, then sum atomic virials
    within each frame. An image of the same atom contributes to strain
    but has no Cartesian response to a translation of its owner.

    Parameters
    ----------
    g_e
        (E, 3) per-edge gradient ``dE/d(edge_vec)``.
    edge_vec
        (E, 3) per-edge displacement ``r_src - r_dst``. Masked values are ignored.
    edge_index
        (2, E) ``[src, dst]`` node endpoints of each edge.
    edge_mask
        (E,) validity mask. Masked edges contribute neither force nor virial.
    n_node
        (nf,) node counts. Frames occupy consecutive blocks before padding.
    node_capacity
        Node axis length N, defaulting to ``sum(n_node)``. Padding nodes
        receive zero force and virial.
    compute_virial
        Whether to assemble the per-atom and frame virials. Both are
        ``None`` when only forces are requested.
    virial_precision
        Accumulation dtype for the frame virial. The default uses the
        per-atom virial dtype.

    Returns
    -------
    force
        (N, 3) per-node force.
    atom_virial
        (N, 3, 3) per-node virial.
    virial
        (nf, 3, 3) per-frame virial.
    """
    return _displacement_derivatives(
        g_e,
        edge_vec if compute_virial else None,
        edge_index,
        edge_mask,
        n_node,
        node_capacity,
        split_virial=False,
        virial_precision=virial_precision,
    )


def pair_force_virial(
    g_p: Array,
    pair_vec: Array,
    pair_index: Array,
    pair_mask: Array,
    n_node: Array,
    node_capacity: int | None = None,
    *,
    compute_virial: bool = True,
) -> tuple[Array, Array | None, Array | None]:
    """Compute forces and virials from unordered pairs listed once per frame.

    Each endpoint receives half the pair virial, independent of the order
    of the two atoms. Atomic virials are summed separately for each frame.

    Parameters
    ----------
    g_p
        (P, 3) per-pair gradient ``dE/d(pair_vec)``.
    pair_vec
        (P, 3) per-pair displacement ``r_src - r_dst``.
    pair_index
        (2, P) ``[src, dst]`` node endpoints of each pair.
    pair_mask
        (P,) validity mask. Masked pairs contribute neither force nor virial.
    n_node
        (nf,) per-frame node counts.
    node_capacity
        Node axis length N, defaulting to ``sum(n_node)``. Padding nodes
        receive zero force and virial.
    compute_virial
        Whether to assemble the per-atom and frame virials. Both are
        ``None`` when only forces are requested.

    Returns
    -------
    force
        (N, 3) per-node force.
    atom_virial
        (N, 3, 3) per-node virial, half of each pair virial per endpoint.
    virial
        (nf, 3, 3) per-frame virial.
    """
    return _displacement_derivatives(
        g_p,
        pair_vec if compute_virial else None,
        pair_index,
        pair_mask,
        n_node,
        node_capacity,
        split_virial=True,
    )


def _displacement_derivatives(
    gradient: Array,
    vector: Array | None,
    index: Array,
    mask: Array,
    n_node: Array,
    node_capacity: int | None,
    *,
    split_virial: bool,
    virial_precision: object | None = None,
) -> tuple[Array, Array | None, Array | None]:
    """Scatter signed endpoint forces and, when a vector is supplied, virials."""
    xp = array_api_compat.array_namespace(gradient)
    # A supplied capacity remains symbolic under export; converting it to int
    # would specialize the dynamic node axis to the trace sample.
    n_out = node_capacity if node_capacity is not None else int(xp.sum(n_node))
    nf = n_node.shape[0]
    if isinstance(n_out, int) and n_out == 0:
        # Discard guards without detaching empty outputs from the energy tape.
        g = gradient[:0, ...]
        src = dst = index[0, :0]
        if vector is not None:
            vector = vector[:0, ...]
    else:
        # Modulo leaves real endpoints unchanged and bounds masked sentinels after
        # export removes symbolic equalities between the input and output axes.
        # Both factors of the virial must be finite on inactive slots.
        # A zero cotangent alone cannot suppress a nonfinite displacement.
        g = xp.where(mask[:, None], gradient, 0.0)
        if vector is not None:
            vector = xp.where(mask[:, None], vector, 0.0)
        src = index[0, ...] % n_out
        dst = index[1, ...] % n_out
    # Forces between two sites of one owner cancel identically. Keeping
    # them in the sums can obscure smaller contributions from other atoms.
    pair_force = xp.where((src != dst)[:, None], g, xp.zeros_like(g))
    force = segment_sum(pair_force, dst, n_out) - segment_sum(pair_force, src, n_out)
    if vector is None:
        return force, None, None

    # The gradient index is first in the virial outer product.
    outer = g[:, :, None] * vector[:, None, :]
    if split_virial:
        half = -0.5 * outer
        atom_virial = segment_sum(half, src, n_out) + segment_sum(half, dst, n_out)
    else:
        atom_virial = -segment_sum(outer, src, n_out)
    # Both endpoints share a frame. Reducing the N nodes instead of the E
    # edges avoids contended updates to the same per-frame accumulator.
    node_frame = frame_id_from_n_node(n_node, n_total=n_out)
    values = atom_virial
    if virial_precision is not None:
        values = xp.astype(values, virial_precision, copy=False)
    virial = segment_sum(values, node_frame, nf)
    return force, atom_virial, virial


def bind_edge_geometry(graph: NeighborGraph, vectors: torch.Tensor) -> None:
    """Bind endpoint differences and mixed-precision images to one pullback."""
    graph.edge_vec = vectors
    selection = graph.selection
    if selection is not None and selection.sources is not None:
        # Children cast both endpoints before subtracting. Link the original
        # images to the displacement leaf without reconstructing rounded values.
        delta = vectors - stop_gradient(vectors)
        graph.selection = dataclasses.replace(
            selection,
            sources=stop_gradient(selection.sources) + delta,
            centers=stop_gradient(selection.centers),
        )


def differentiable_geometry(graph: NeighborGraph) -> NeighborGraph:
    """Bind the local geometry without mutating a graph shared by tasks.

    Complete molecules use one Cartesian leaf for global attention and
    local descriptors. Existing differentiable edge or coordinate inputs
    keep their outer autograd graph while non-differentiable geometries
    receive fresh local leaves.
    """
    graph = dataclasses.replace(graph)
    selection, coord = graph.selection, graph.coord
    if coord is None:
        vectors = graph.edge_vec
        if not vectors.requires_grad:
            vectors = stop_gradient(vectors).requires_grad_(True)
        bind_edge_geometry(graph, vectors)
        return graph

    if not coord.requires_grad:
        graph.coord = stop_gradient(coord).requires_grad_(True)
    if selection is not None:
        src, dst = graph.edge_index
        centers = graph.coord
        graph.selection = dataclasses.replace(
            selection,
            centers=centers,
            sources=centers[src] if selection.sources is not None else None,
        )
        endpoints = centers.to(graph.edge_vec.dtype)
        graph.edge_vec = endpoints[src] - endpoints[dst]
    return graph


def force_dtype(graph: NeighborGraph) -> torch.dtype:
    """Return the dtype of forces differentiated from ``graph`` before output casts."""
    if graph.coord is not None:
        return graph.coord.dtype
    if graph.selection is not None and graph.selection.displacements is not None:
        return graph.selection.displacements.dtype
    return graph.edge_vec.dtype


def edge_energy_deriv(
    energy: torch.Tensor,
    graph: NeighborGraph,
    *,
    node_capacity: int | None = None,
    compute_virial: bool = True,
    do_atomic_virial: bool = False,
    create_graph: bool = False,
    topologies: Sequence[PairGraph | KGrid | MeshGrid] = (),
    node_mask: torch.Tensor | None = None,
    spin_leaf: torch.Tensor | None = None,
    project: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return force, optional atomic and frame virials, and the optional spin gradient.

    A single backward pass gives g_e = dE/d(edge_vec). Full-neighborhood
    inference can fuse the force and virial scatters on CSR inputs. Ranked
    graphs use the shared array implementation to distinguish the force
    and strain contributions of periodic images of the same atom.

    Each topology contributes through its own geometry. Pair vectors use
    the same signed endpoint scatter as descriptor edges. The negative
    gradients of reciprocal-space positions and strain supply the direct
    force and cell virial. Native spins share the same backward pass.

    Parameters
    ----------
    energy
        Reduced energy with shape (nf,) or a scalar.
    graph
        Geometry and ownership of the batch. The energy depends on the
        displacement leaf ``graph.edge_vec`` with shape (E, 3). Selected
        images retain their strain displacements in ``graph.selection``.
    node_capacity
        Node-axis length N, defaulting to the sum of the frame counts.
        Supply the symbolic input extent during tracing to avoid reading
        a tensor value on the host.
    compute_virial
        Whether to differentiate cell strain and assemble virials.
    do_atomic_virial
        Whether to materialize the per-atom virial.
    create_graph
        Whether to retain derivatives of the force for training or curvature.
    topologies
        Topologies on the same node axis whose ``LEAVES`` are further
        autograd leaves of ``energy``.
    node_mask
        (N,) mask selecting the owned nodes that share the cell virial.
    spin_leaf
        (N, 3) per-node native-spin autograd leaf of ``energy``, or ``None``.
    project
        Optional zero-sum redistribution of the atomic virial.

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
    from deepmd.execution.response.topology import (
        active_topology_leaves,
        topology_force_virial,
    )

    edge_vec, n_node, selection = graph.edge_vec, graph.n_node, graph.selection
    if do_atomic_virial and not compute_virial:
        raise ValueError("Atomic virials require compute_virial=True")
    if node_capacity is None:
        node_capacity = int(n_node.sum())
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
        virial_precision = energy_dtype(torch)
    correction = project(g_e) if do_atomic_virial and project is not None else None
    # Higher derivatives require the differentiable array operations.
    # A ranked graph may use separate vectors for strain and site geometry.
    assembled = None
    if compute_virial and not create_graph and selection is None:
        assembled = try_csr_force_virial(
            g_e,
            edge_vec,
            graph,
            node_capacity=node_capacity,
            do_atomic_virial=do_atomic_virial,
        )
    if assembled is None:
        assembled = edge_force_virial(
            g_e,
            edge_vec,
            graph.edge_index,
            graph.edge_mask,
            n_node,
            node_capacity=node_capacity,
            compute_virial=compute_virial,
            virial_precision=virial_precision,
        )
    force, atom_virial, virial = assembled
    if correction is not None:
        assert atom_virial is not None
        atom_virial = atom_virial + correction.to(atom_virial.dtype)
    if topologies:
        force, atom_virial, virial = topology_force_virial(
            topologies,
            g_leaves,
            n_node,
            force.shape[0],
            n_local=graph.n_local,
            node_mask=node_mask,
            compute_virial=compute_virial,
            do_atomic_virial=do_atomic_virial,
            force=force,
            atom_virial=atom_virial,
            virial=virial,
        )
    return force, (atom_virial if do_atomic_virial else None), virial, g_spin


def _components(values: list[torch.Tensor], *shape: int) -> torch.Tensor:
    """Restore the fitting axes without copying a scalar head's response."""
    value = values[0] if len(values) == 1 else torch.stack(values, dim=1)
    return value.reshape(shape)


def fit_output_to_model_output_graph(
    fit_ret: dict[str, torch.Tensor],
    fit_output_def: FittingOutputDef,
    graph: NeighborGraph,
    do_atomic_virial: bool = False,
    create_graph: bool = True,
    mask: torch.Tensor | None = None,
    node_capacity: int | None = None,
    n_local: torch.Tensor | None = None,
    spin_leaf: torch.Tensor | None = None,
    topologies: dict[str, PairGraph | KGrid | MeshGrid] | None = None,
    *,
    compute_force: bool = True,
    compute_virial: bool = True,
    hvp_probes: torch.Tensor | None = None,
    hessian_layout: tuple[torch.Tensor, int] | None = None,
    coordinate_virial: CoordinateVirial | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiate each reduced component through all its geometry inputs.

    The reduction sums or averages the owned centers of each frame before
    differentiation. Ghost energies are excluded but ghost coordinates
    still receive their partial forces. A Cartesian force is needed to form
    an exact Hessian or Hessian-vector product even if the caller omits the
    force itself.

    Parameters
    ----------
    fit_ret
        Node values with shape (N, *shape) for each fitted field.
    fit_output_def
        Fitting shapes, reductions and supported derivatives.
    graph
        Geometry with a Cartesian leaf for complete molecules or a relative
        displacement leaf for graph models.
    do_atomic_virial
        Whether to include the per-node virial contributions.
    create_graph
        Whether final derivatives retain a parameter pullback for training.
    mask
        Optional selection with shape (N,) to apply to raw fitting rows.
        Atomic model outputs carry their applied mask with the predictions.
    node_capacity
        Bound of the input node axis indexed by the edges. Passing the input
        symbol preserves this bound across exported graphs of different sizes.
    n_local
        Optional override for the owned prefix length of each frame.
    spin_leaf
        Magnetic moments with shape (N, 3) for a magnetic force request.
    topologies
        Additional coordinate and cell dependencies of the same energy.
    compute_force
        Whether to return the Cartesian force.
    compute_virial
        Whether to differentiate the energy under cell strain.
    hvp_probes
        Cartesian directions with shape (N, 3, K) for scalar energy.
    hessian_layout
        Compact-to-rectangular indices and padded width for a full Hessian.
    coordinate_virial
        Site-centered allocation of the edge virial.

    Returns
    -------
    dict
        The fitted fields and their frame reductions. Derivatives append
        Cartesian components to the fitting shape, with three per force
        and nine per virial. Full Hessians have two frame-local Cartesian
        axes. Products have the same shape as the supplied probes.
    """
    from deepmd.execution.response.curvature import (
        graph_hessian_products,
    )
    from deepmd.execution.response.virial import (
        coordinate_force_virial,
    )

    if hvp_probes is not None and not fit_output_def.is_energy():
        raise ValueError("Hessian-vector products require scalar energy")
    n_node = graph.n_node
    nf = n_node.shape[0]
    # The input shape retains the symbolic node axis without a host read.
    n = (
        node_capacity
        if node_capacity is not None
        else next(iter(fit_ret.values())).shape[0]
    )
    if n_local is not None and n_local is not graph.n_local:
        graph = dataclasses.replace(graph, n_local=n_local)
    geometry = () if topologies is None else tuple(topologies.values())
    # A force is an intermediate of either second derivative. Only
    # training retains the mixed derivatives of the final predictions.
    force_graph = create_graph or hvp_probes is not None or hessian_layout is not None
    # A native scalar sum avoids a contended index_add on dynamic node axes.
    # Higher derivatives use the differentiable Array API scatter.
    use_scalar_sum = (
        not force_graph and fused_operators_enabled() and frame_scalar_sum_available()
    )
    site_centered = graph.coord is not None or (
        coordinate_virial is not None and coordinate_virial.active
    )
    moment_rows: dict[str, torch.Tensor] | None = (
        {} if do_atomic_virial and site_centered else None
    )
    model_ret, _ = reduce_atomic_outputs(
        fit_ret,
        fit_output_def,
        n_node,
        mask=mask,
        node_capacity=n,
        n_local=n_local,
        graph_n_local=graph.n_local,
        scalar_sum=frame_scalar_sum if use_scalar_sum else None,
        moment_rows=moment_rows,
    )
    for name, field in fit_output_def.items():
        if not field.reducible or not field.r_differentiable:
            continue
        project = hvp_probes is not None and name == "energy"
        hessian = hessian_layout is not None and (field.r_hessian or name == "energy")
        virial = compute_virial and field.c_differentiable
        atomic_virial = virial and do_atomic_virial
        atomic = (
            moment_rows[name] if atomic_virial and moment_rows is not None else None
        )
        spatial = compute_force or virial or hessian or project
        if not spatial and spin_leaf is None:
            continue
        reduced = model_ret[get_reduce_name(name)].reshape(nf, field.size)
        forces: list[torch.Tensor] = []
        site_virials: list[torch.Tensor] = []
        virials: list[torch.Tensor] = []
        magnetic: list[torch.Tensor] = []
        hessians: list[torch.Tensor] = []
        for column in range(field.size):
            energy = reduced[:, column]
            if not spatial:
                # A magnetic-only loss differentiates moments at fixed geometry.
                assert spin_leaf is not None
                (spin_grad,) = torch.autograd.grad(
                    energy.sum(),
                    spin_leaf,
                    create_graph=create_graph,
                    retain_graph=True,
                )
                magnetic.append(-spin_grad)
                continue
            if graph.coord is not None:
                force, site, frame = coordinate_force_virial(
                    energy,
                    graph.coord,
                    n_node,
                    atomic=atomic.reshape(n, field.size)[:, column]
                    if atomic is not None
                    else None,
                    compute_virial=virial,
                    create_graph=force_graph,
                )
                spin_grad = None
            else:
                force, site, frame, spin_grad = edge_energy_deriv(
                    energy,
                    graph,
                    node_capacity=n,
                    compute_virial=virial,
                    do_atomic_virial=atomic_virial,
                    create_graph=force_graph,
                    topologies=geometry,
                    node_mask=mask if mask is not None else fit_ret.get("mask"),
                    spin_leaf=spin_leaf,
                    project=coordinate_virial.component(
                        graph, atomic, column, create_graph=force_graph
                    )
                    if atomic is not None and coordinate_virial is not None
                    else None,
                )
            if compute_force:
                forces.append(force)
            if project:
                model_ret["hvp"] = graph_hessian_products(
                    force,
                    graph,
                    geometry,
                    create_graph=create_graph,
                    probes=hvp_probes,
                )
            if hessian:
                hessians.append(
                    graph_hessian_products(
                        force,
                        graph,
                        geometry,
                        create_graph=create_graph,
                        layout=hessian_layout,
                    )
                )
            if virial:
                assert frame is not None
                virials.append(frame)
            if atomic_virial:
                assert site is not None
                site_virials.append(site)
            if spin_grad is not None:
                magnetic.append(-spin_grad)

        dr, dc = get_deriv_name(name)
        shape = field.shape
        if forces:
            model_ret[dr] = _components(forces, n, *shape, 3)
        if hessians:
            width = hessians[0].shape[-1]
            model_ret[get_hessian_name(name)] = _components(
                hessians, nf, *shape, width, width
            )
        if magnetic:
            model_ret[get_deriv_name_mag(name)] = _components(magnetic, n, *shape, 3)
        if virials:
            model_ret[get_reduce_name(dc)] = _components(virials, nf, *shape, 9)
        if site_virials:
            model_ret[dc] = _components(site_virials, n, *shape, 9)
    return model_ret
