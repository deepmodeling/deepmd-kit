# SPDX-License-Identifier: LGPL-3.0-or-later
"""Forces and virials from the geometry leaves of a graph energy.

The array scatters are shared with dpmodel. One backward pass differentiates
the energy with respect to every geometry leaf. Molecular and multihop
atomic virials also require three projections of the atomic energies.
"""

import dataclasses
from collections.abc import (
    Callable,
    Sequence,
)

import torch

from deepmd.dpmodel import (
    FittingOutputDef,
    get_deriv_name,
    get_hessian_name,
    get_reduce_name,
)
from deepmd.dpmodel.model.edge_transform_output import (
    reduce_atomic_outputs,
)
from deepmd.dpmodel.neighbor.graph import (
    KGrid,
    MeshGrid,
    NeighborGraph,
    PairGraph,
    edge_force_virial,
    frame_id_from_n_node,
    segment_sum,
)
from deepmd.dpmodel.output_def import (
    get_deriv_name_mag,
)
from deepmd.execution.geometry.hessian import (
    graph_hessian_products,
)
from deepmd.execution.geometry.topology import (
    active_topology_leaves,
    topology_force_virial,
)
from deepmd.execution.geometry.virial import (
    CoordinateVirial,
    coordinate_force_virial,
)
from deepmd.execution.kernels.dispatch import (
    backend_device_type,
    fused_operators_enabled,
    triton_infer_level,
    use_cutile_infer,
)
from deepmd.execution.kernels.graph.edge_force_virial import (
    edge_force_virial as fused_edge_force_virial,
)
from deepmd.execution.kernels.graph.edge_force_virial import (
    frame_scalar_sum,
    frame_scalar_sum_available,
)
from deepmd.execution.kernels.graph.edge_force_virial import (
    op_available as fused_scatter_available,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)


def bind_edge_geometry(graph: NeighborGraph, vectors: torch.Tensor) -> None:
    """Bind endpoint differences and mixed-precision images to one pullback."""
    graph.edge_vec = vectors
    selection = graph.selection
    if selection is not None and selection.sources is not None:
        # Children cast both endpoints before subtracting. Link the original
        # images to the displacement leaf without reconstructing rounded values.
        delta = vectors - vectors.detach()
        graph.selection = dataclasses.replace(
            selection,
            sources=selection.sources.detach() + delta,
            centers=selection.centers.detach(),
        )


def differentiable_geometry(graph: NeighborGraph) -> NeighborGraph:
    """Bind the local geometry without mutating a graph shared by tasks.

    Complete molecules use one Cartesian leaf for global attention and
    local descriptors. A selected graph can carry a dependency on an
    outer potential. Full neighborhoods own independent edge leaves.
    """
    graph = dataclasses.replace(graph)
    selection, coord = graph.selection, graph.coord
    if coord is None:
        vectors = graph.edge_vec
        if selection is None or not vectors.requires_grad:
            vectors = vectors.detach().requires_grad_(True)
        bind_edge_geometry(graph, vectors)
        return graph

    if not coord.requires_grad:
        graph.coord = coord.detach().requires_grad_(True)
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


def edge_energy_deriv(
    energy: torch.Tensor,
    graph: NeighborGraph,
    *,
    node_capacity: int | None = None,
    compute_virial: bool = True,
    do_atomic_virial: bool = False,
    create_graph: bool = False,
    force_precision: torch.dtype | None = None,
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
        the reduced per-frame energy to differentiate. ``(nf,)`` (or scalar).
    graph
        Geometry and ownership of the batch. The energy depends on the
        displacement leaf ``graph.edge_vec`` with shape (E, 3). Selected
        images retain their strain displacements in ``graph.selection``.
    node_capacity
        Static node-axis size ``N``.  ``None`` (eager default) falls back to
        ``int(n_node.sum())``.  Pass a static value (e.g. ``atype.shape[0]``)
        to keep this function trace-safe under ``make_fx``/``torch.export``.
    compute_virial
        Whether to differentiate cell strain and assemble virials.
    do_atomic_virial
        whether to materialize the per-atom virial (else ``None`` is returned).
    create_graph
        Whether to retain derivatives of the force for training or curvature.
    force_precision
        Optional scatter precision for first-order inference. A retained
        derivative uses the precision of the displacement leaf.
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
    edge_vec, edge_index, edge_mask = graph.edge_vec, graph.edge_index, graph.edge_mask
    n_node, selection = graph.n_node, graph.selection
    destination_order = graph.destination_order
    destination_row_ptr = graph.destination_row_ptr
    source_order, source_row_ptr = graph.source_order, graph.source_row_ptr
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
        and (destination_order is not None or graph.destination_sorted)
        and destination_row_ptr is not None
        and source_order is not None
        and source_row_ptr is not None
    )
    if use_csr and graph.destination_sorted:
        destination_order = edge_index.new_empty(0)
    nv_csr = use_csr and is_nvidia(backend_device_type())
    use_cutile_assembly = nv_csr and g_e.is_cuda and use_cutile_infer()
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
    elif nv_csr and (triton_infer_level() >= 1 or use_cutile_assembly):
        # Inference: assemble force and per-atom virial with two CSR segment
        # reductions instead of three ``index_add`` scatters (which serialize
        # on colliding edges) and a materialized ``(E, 9)`` outer product. The
        # graph already owns both stable endpoint views, so no topology sort is
        # repeated here.
        if use_cutile_assembly:
            from deepmd.execution.kernels.graph.gpu.nv.cutile_force import (
                edge_force_assembly,
            )
        else:
            from deepmd.execution.kernels.graph.gpu.nv.triton_force import (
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
    force_precision
        Scatter precision for first-order inference.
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
    # The atomic model zeroes non-owned rows after calibration.
    # Raw fitting rows and explicit ownership overrides still require it.
    if n_local is None and (mask is not None or "mask" not in fit_ret):
        n_local = graph.n_local
    model_ret = reduce_atomic_outputs(
        fit_ret,
        fit_output_def,
        n_node,
        mask=mask,
        node_capacity=n,
        n_local=n_local,
        scalar_sum=frame_scalar_sum if use_scalar_sum else None,
    )
    for name, field in fit_output_def.get_data().items():
        if not field.reducible or not field.r_differentiable:
            continue
        atomic = fit_ret[name]
        project = hvp_probes is not None and name == "energy"
        hessian = hessian_layout is not None and (field.r_hessian or name == "energy")
        virial = compute_virial and field.c_differentiable
        atomic_virial = virial and do_atomic_virial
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
                    if atomic_virial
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
                    force_precision=force_precision,
                    topologies=geometry,
                    node_mask=mask if mask is not None else fit_ret.get("mask"),
                    spin_leaf=spin_leaf,
                    project=coordinate_virial.component(
                        graph,
                        atomic,
                        column,
                        intensive=field.intensive,
                        create_graph=force_graph,
                    )
                    if atomic_virial and coordinate_virial is not None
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
