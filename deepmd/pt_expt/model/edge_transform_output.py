# SPDX-License-Identifier: LGPL-3.0-or-later
"""Autograd assembly: graph energy -> force/virial/atom_virial via grad(E, edge_vec).

torch-only. The pure-array scatters (edge_force_virial, pair_force_virial) are
shared with dpmodel; this module supplies the single backward pass that
produces the gradient of the energy with respect to every geometry leaf: the
edge vectors of the neighbor graph and the geometry leaves of the topologies.
"""

import dataclasses
from collections.abc import (
    Sequence,
)

import torch

from deepmd.dpmodel import (
    FittingOutputDef,
    get_deriv_name,
    get_reduce_name,
)
from deepmd.dpmodel.model.edge_transform_output import (
    node_ownership_mask,
)
from deepmd.dpmodel.output_def import (
    get_deriv_name_mag,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    KGrid,
    MeshGrid,
    NeighborGraph,
    PairGraph,
    edge_force_virial,
    frame_id_from_n_node,
    node_validity_mask,
    pair_force_virial,
    segment_sum,
)
from deepmd.pt.utils import (
    env,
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
    do_atomic_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Force and virial of a reciprocal-space energy from its geometry leaves.

    The gradient with respect to the node positions is the negative force,
    and that with respect to the zero strain of every frame the negative
    virial. The atomic virial takes ``F_i (x) r_i`` at every node, the force
    index first as for the edge virial, and shares the rest of the virial of
    the frame, the part of the cell, evenly over its owned nodes, so that the
    nodes of a frame sum to its virial; the halo nodes, images that carry no
    charge, take no share.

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
    atom_virial = force[:, :, None] * coord.to(force.dtype)[:, None, :]
    remainder = virial - segment_sum(atom_virial, frame_id, n_node.shape[0])
    if n_local is None:
        owned = node_validity_mask(n_node, n_total)
        count = n_node
    else:
        owned = node_ownership_mask(n_node, n_local, n_total)
        count = n_local
    share = owned.to(force.dtype) / torch.clamp(
        count.to(force.dtype)[frame_id], min=1.0
    )
    atom_virial = atom_virial + remainder[frame_id] * share[:, None, None]
    return force, atom_virial, virial


def topology_force_virial(
    topologies: Sequence[PairGraph | KGrid | MeshGrid],
    g_leaves: Sequence[torch.Tensor],
    n_node: torch.Tensor,
    node_capacity: int,
    *,
    n_local: torch.Tensor | None = None,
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
    spin_leaf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return force, optional atomic and frame virials, and the optional spin gradient.

    g_e = dE/d(edge_vec) via one torch.autograd.grad, then the shared
    edge_force_virial scatter. At ``DP_CUDA_INFER >= 1`` (and with the C++
    operator library loaded) the scatter runs through the fused
    ``deepmd::edge_force_virial`` operator instead of the array-API kernel
    chain; the routing is device-free so a CPU ``make_fx`` trace bakes the
    operator into the exported graph.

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
        (E,) destination/source-grouped edge permutations.
    destination_row_ptr, source_row_ptr
        (N + 1,) destination/source CSR offsets.
    destination_sorted
        Whether the payload is already destination-major, which makes
        ``destination_order`` the identity. The fused operator then receives an
        empty permutation and indexes the rows directly, so a producer never
        has to materialize it: at a production system size it is eight bytes
        per edge of pure redundancy.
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
        owned; the owned nodes share the virial of a cell.
    spin_leaf
        (N, 3) per-node native-spin autograd leaf of ``energy``, or ``None``.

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
    if (
        force_precision is not None
        and not create_graph
        and g_e.dtype != force_precision
    ):
        g_e = g_e.to(force_precision)
        if compute_virial:
            edge_vec = edge_vec.to(force_precision)
    # The fused inference operators assemble force and virial together.
    use_csr = (
        compute_virial
        and not create_graph
        and (destination_order is not None or destination_sorted)
        and destination_row_ptr is not None
        and source_order is not None
        and source_row_ptr is not None
    )
    use_cutile_assembly = use_csr and g_e.is_cuda and use_cutile_infer()
    if use_csr and fused_operators_enabled() and fused_scatter_available():
        n_cap = node_capacity if node_capacity is not None else int(n_node.sum())
        force, atom_virial, virial, _ = fused_edge_force_virial(
            g_e,
            edge_vec,
            edge_index,
            edge_mask,
            edge_index.new_empty(0) if destination_sorted else destination_order,
            destination_row_ptr,
            source_order,
            source_row_ptr,
            n_node,
            edge_vec.new_empty(0),
            n_cap,
            do_atomic_virial,
        )
    elif (
        use_csr
        and destination_order is not None
        and (triton_infer_level() >= 1 or use_cutile_assembly)
    ):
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
        )
    if topologies:
        force, atom_virial, virial = topology_force_virial(
            topologies,
            g_leaves,
            n_node,
            force.shape[0],
            n_local=n_local,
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

    # owned-node (multi-rank ghost) mask: (N,) bool, True for owned rows.
    # Computed once (array-API pure, works directly on torch tensors) and
    # applied to every reducible per-node value BEFORE its segment_sum, so
    # the downstream force/virial autograd (which differentiates the
    # ALREADY-masked ``<var>_redu``) only carries owned-energy terms.
    owned = node_ownership_mask(n_node, n_local, N) if n_local is not None else None
    owned_e = owned.to(redu_prec) if owned is not None else None
    model_ret: dict[str, torch.Tensor] = dict(fit_ret.items())
    for kk, vv in fit_ret.items():
        vdef = fit_output_def[kk]
        if not vdef.reducible:
            continue
        kk_redu = get_reduce_name(kk)
        # Reduce axis 0 (the flat atom axis) per frame.
        vv_e = vv.to(redu_prec)  # (N, *shape)
        if owned_e is not None:
            vv_e = vv_e * owned_e.reshape(N, *([1] * (vv_e.ndim - 1)))
        redu = reduce_by_frame(vv_e)  # (nf, *shape)
        if vdef.intensive:
            if mask is not None:
                # Real-atom count per frame.
                cnt_mask = mask.to(redu_prec)
                if owned_e is not None:
                    cnt_mask = cnt_mask * owned_e
                cnt = reduce_by_frame(cnt_mask)  # (nf,)
                # broadcast cnt to (nf, 1, ..., 1) to match redu shape
                cnt = cnt.reshape(nf, *([1] * (redu.ndim - 1)))
            elif owned_e is not None:
                cnt = reduce_by_frame(owned_e).reshape(nf, *([1] * (redu.ndim - 1)))
            else:
                cnt = n_node.to(redu_prec).reshape(nf, *([1] * (redu.ndim - 1)))
            redu = redu / cnt.clamp_min(1)
        model_ret[kk_redu] = redu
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
) -> dict[str, torch.Tensor]:
    """Graph analogue of the dense pt_expt ``fit_output_to_model_output``.

    OUTPUT-AGNOSTIC: reduces EVERY reducible fitting output (cast to energy
    precision, summed/averaged per frame via ``segment_sum`` over ``frame_id``)
    and, for every reducible + ``r_differentiable`` output, assembles
    per-component force / virial / (optional) atom-virial from
    :func:`edge_energy_deriv` (one ``grad`` w.r.t. ``edge_vec`` per scalar
    component, then the shared full-to-``src`` scatter).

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
        the :class:`~deepmd.dpmodel.utils.neighbor_graph.NeighborGraph`. Its
        ``edge_vec`` MUST be the autograd leaf for ``fit_ret`` (the force backward
        differentiates the reduced energy w.r.t. it); ``edge_index``/``edge_mask``
        define the scatter, ``n_node`` the node->frame map.
    do_atomic_virial
        Whether to also assemble the per-atom virial ``<var>_derv_c``.
    create_graph
        Whether the backward retains a graph (training).
    mask
        (N,) flat realness mask; used only for intensive-output reduction.
    node_capacity
        Authoritative node-axis size ``N`` = the scatter bound for the
        per-node force/atom-virial assembly. Pass the INPUT ``atype.shape[0]``
        (the pristine node-axis symbol that ``edge_index`` indexes into by
        construction); ``None`` falls back to the descriptor/fitting output's
        ``fit_ret.shape[0]`` (value-equal). This makes the scatter bound the
        input node axis rather than a re-derived shape -- hardening; the actual
        CUDA out-of-bounds device-assert is prevented by the index clamp in
        :func:`~deepmd.dpmodel.utils.neighbor_graph.derivatives.edge_force_virial`.
    n_local
        ``(nf,)`` per-frame OWNED node counts for multi-rank ghost exclusion
        (owned-prefix layout, :func:`~deepmd.dpmodel.model.edge_transform_output.node_ownership_mask`).
        When given, every reducible per-node value is masked to zero on ghost
        rows (index ``>= n_local[frame]``) BEFORE the per-frame
        ``segment_sum`` -- each ghost atom is owned (and counted) on another
        rank, so it must not double-count into THIS rank's differentiated
        energy. Critically, the mask is applied BEFORE ``edge_energy_deriv``
        differentiates the reduced value, so ``grad(energy, edge_vec)`` (and
        therefore force/virial/atom-virial) only carries owned-energy terms.
        The per-node output (``<var>``) itself stays FULL/unmasked (the C++
        caller slices owned rows itself; ghost partial forces are
        reverse-commed by LAMMPS -- dpa1-MP precedent). ``None`` (default):
        unchanged single-rank behavior.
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
    model_ret = reduce_atomic_outputs(
        fit_ret,
        fit_output_def,
        n_node,
        mask=mask,
        node_capacity=N,
        n_local=n_local,
        create_graph=create_graph,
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
        ff_list: list[torch.Tensor] = []
        av_list: list[torch.Tensor] = []
        vir_list: list[torch.Tensor] = []
        mag_list: list[torch.Tensor] = []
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
                do_atomic_virial=(vdef.c_differentiable and do_atomic_virial),
                create_graph=create_graph,
                force_precision=force_precision if not create_graph else None,
                topologies=() if topologies is None else tuple(topologies.values()),
                n_local=n_local,
                spin_leaf=spin_leaf,
            )
            # force (N, 3) -> (N, 1, 3)  [flat; caller unravels at I/O boundary]
            if compute_force:
                ff_list.append(force.reshape(N, 1, 3))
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
