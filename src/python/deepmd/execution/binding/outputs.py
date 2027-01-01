# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiate the physical outputs of a selected graph calculation."""

from collections.abc import (
    Callable,
)
from contextlib import (
    nullcontext,
)
from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.conditions.inputs import (
    bind_model_charge_spin,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    OutputRequest,
    get_deriv_name,
    get_deriv_name_mag,
    get_reduce_name,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    mask_graph_spin,
)
from deepmd.execution.binding.vacuum import (
    fused_atom_bias,
)
from deepmd.execution.compile.capture import (
    has_differentiable_input,
    has_module_hooks,
)
from deepmd.execution.compile.fx import (
    stop_gradient,
)
from deepmd.execution.exchange.local import (
    HostExchange,
)
from deepmd.execution.geometry.batch import (
    check_owned_frames,
)
from deepmd.execution.geometry.spin import (
    project_site_geometry,
)
from deepmd.execution.kernels.matching.compact import (
    ModelParts,
)
from deepmd.execution.kernels.matching.composition import (
    fused_energy_force_enabled,
)
from deepmd.execution.response.edges import (
    differentiable_geometry,
    fit_output_to_model_output_graph,
)
from deepmd.execution.response.topology import (
    releaf_topologies,
)
from deepmd.execution.response.virial import (
    CoordinateVirial,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
    parameter_gradients_enabled,
)
from deepmd.tensors.array_api import (
    xp_type_indices,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.composition.evaluation.computation import (
        RowExchange,
    )
    from deepmd.dpmodel.composition.models.deep_spin import (
        SpinModelBase,
    )
    from deepmd.execution.geometry.frames import (
        GraphInputs,
    )


def _fused_energy_force_graph(
    model: Any,
    graph: Any,
    atype: torch.Tensor,
    fields: OutputRequest,
    spin: torch.Tensor | None = None,
) -> dict[str, torch.Tensor] | None:
    """Evaluate fused inference with the atomic masks and folded reference bias."""
    from deepmd.dpmodel.composition.evaluation.selection import (
        BUILTIN_ATOMIC_MODELS,
        BUILTIN_MODELS,
    )

    am = model.atomic_model
    parts = ModelParts.resolve(am)
    if parts is None or parts.learned.has_long_range():
        # The descriptor pipelines evaluate no long-range module.
        return None
    learned, pair_potential = parts
    if (
        type(model) not in BUILTIN_MODELS
        or type(am) not in BUILTIN_ATOMIC_MODELS
        or type(learned) not in BUILTIN_ATOMIC_MODELS
        or has_module_hooks(*model.modules())
    ):
        return None
    desc, fit = learned.descriptor, learned.fitting_net
    from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
        DescrptDPA4C,
    )
    from deepmd.execution.kernels.dpa4c.selection import (
        resolve_fused_energy_force,
    )

    if type(desc) is not DescrptDPA4C:
        return None
    if fit.vacuum_ref and not fit.uniform_conditioning():
        # A site-dependent vacuum reference requires autograd because
        # the fused operator accepts only per-type biases.
        return None
    fused = resolve_fused_energy_force(desc, fit, graph, pair_potential)
    if fused is None:
        return None
    graph, atype, real, output_mask = am._prepare_graph_inputs(graph, atype)
    out = fused(
        graph,
        atype,
        output_mask,
        fused_atom_bias(am, learned),
        atype.shape[0],
        fields.atom_virial,
        spin=mask_graph_spin(spin, real) if spin is not None else None,
        pair_table=pair_potential.pair_table if pair_potential is not None else None,
    )
    # Every implementation returns the same six outputs; a descriptor without
    # native spin leaves the magnetic force empty.
    energy, atom_energy, force, virial, atom_virial, force_mag = out
    var = fit.var_name
    ret = {
        var: atom_energy,
        get_reduce_name(var): energy,
        "mask": output_mask.to(torch.int32),
    }
    n = atype.shape[0]
    force_key, virial_key = get_deriv_name(var)
    ret[force_key] = force.reshape(n, 1, 3)
    if fields.virial:
        ret[get_reduce_name(virial_key)] = virial.reshape(graph.n_node.shape[0], 1, 9)
    if fields.magnetic:
        if force_mag.ndim != 2:
            # A descriptor without magnetic response needs the autograd route.
            return None
        ret[get_deriv_name_mag(var)] = force_mag.reshape(n, 1, 3)
    if fields.atom_virial:
        ret[virial_key] = atom_virial.reshape(n, 1, 9)
    return ret


class AtomicPrediction(NamedTuple):
    """Node values and their geometric leaves on the physical atom axis.

    The input capacity bounds every scatter under symbolic tracing. It
    includes halo and padding rows even when an atomic output omits them.
    """

    values: dict[str, torch.Tensor]
    graph: NeighborGraph
    node_capacity: int
    spin: torch.Tensor | None
    coordinate_virial: CoordinateVirial | None


def _predict_atoms(
    model: torch.nn.Module,
    inputs: "GraphInputs",
    fields: OutputRequest,
    request: frozenset[str] | None,
    exchange: "RowExchange | None",
    topologies: dict[str, Any] | None,
    mat_draws: tuple[torch.Tensor | None, ...] | None,
    sites_fn: Callable | None,
) -> AtomicPrediction:
    """Evaluate the atomic model on its own Cartesian or displacement leaves."""
    if model.site_offsets is not None:
        return _predict_site_pairs(
            model, inputs, fields, request, exchange, topologies, mat_draws, sites_fn
        )
    graph, atype, spin, fparam, aparam, charge_spin = inputs
    selection = graph.selection
    if spin is not None and fields.magnetic and not spin.requires_grad:
        spin = stop_gradient(spin).requires_grad_(True)
    if fields.spatial:
        graph = differentiable_geometry(graph)
    values, _ = model._site_outputs(
        graph,
        atype,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        spin=spin,
        exchange=exchange,
        feature_outputs=None,
        topologies=topologies,
        mat_draws=mat_draws,
        sites_fn=sites_fn,
    )
    projection = None
    if (
        selection is not None
        and fields.atom_virial
        and model.atomic_model.uses_multihop_geometry()
    ):
        projection = CoordinateVirial(selection.centers, True)
    return AtomicPrediction(values, graph, atype.shape[0], spin, projection)


def _predict_site_pairs(
    model: "SpinModelBase",
    inputs: "GraphInputs",
    fields: OutputRequest,
    request: frozenset[str] | None,
    exchange: "RowExchange | None",
    topologies: dict[str, Any] | None,
    mat_draws: tuple[torch.Tensor | None, ...] | None,
    sites_fn: Callable | None,
) -> AtomicPrediction:
    """Evaluate both sites and bind their derivatives to physical atoms.

    Types and graph counts include both sites. Spins, atom parameters,
    Cartesian directions and communication plans refer to physical atoms.
    Each physical image retains its displacement at fixed spin for the
    cell derivative. Halo responses remain on their physical halo rows.
    """
    graph, atype, spin, fparam, aparam, charge_spin = inputs
    # The public count is in physical atoms, whereas the backbone
    # evaluates two sites per physical atom. Its leaf bindings are local.
    sites = replace(
        graph, n_global=None if graph.n_global is None else 2 * graph.n_global
    )
    selection = sites.selection
    index = model._site_index(sites, atype, spin, topologies)
    assert spin is not None and selection is not None
    if fields.virial and selection.displacements is None:
        raise ValueError("A virtual-site virial requires physical image displacements.")
    if fields.magnetic and not spin.requires_grad:
        spin = stop_gradient(spin).requires_grad_(True)
    physical_types = atype[index.real]
    offset = model.virtual_displacement(spin, physical_types, model.virtual_scale_mask)
    multihop = fields.atom_virial and model.atomic_model.uses_multihop_geometry()
    graph, edge_centers = project_site_geometry(
        sites,
        index,
        offset,
        cartesian=fields.spatial,
        magnetic=spin.requires_grad,
        multihop_virial=multihop,
    )
    physical = model._physical_predictions(
        sites,
        index,
        atype,
        fparam,
        aparam,
        charge_spin,
        exchange,
        mat_draws=mat_draws,
        sites_fn=sites_fn,
    )
    if request is None or "mask_mag" in request:
        physical["mask_mag"] = model.magnetic_mask(physical_types)
    projection = None
    if multihop:
        projection = CoordinateVirial(
            graph.selection.centers, True, edge_centers=edge_centers
        )
    return AtomicPrediction(physical, graph, spin.shape[0], spin, projection)


def evaluate_graph_outputs(
    model: torch.nn.Module,
    inputs: "GraphInputs",
    *,
    do_atomic_virial: bool = False,
    comm_dict: "dict[str, torch.Tensor] | RowExchange | None" = None,
    topologies: dict[str, Any] | None = None,
    hvp_probes: torch.Tensor | None = None,
    compute_virial: bool = True,
    hessian_layout: tuple[torch.Tensor, int] | None = None,
    request: frozenset[str] | None = None,
    fields: OutputRequest | None = None,
    mat_draws: tuple[torch.Tensor | None, ...] | None = None,
    sites_fn: Callable | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate the requested atomic fields and geometric responses.

    Atomic outputs use a flat node axis. Frame reductions and their
    derivatives include only owned centers. Full neighborhoods attribute
    each edge virial to its source. Selected neighborhoods retain the
    site-centered decomposition when atomic virials are requested.
    BatchGraph restores the frame layout at the model boundary.

    Parameters
    ----------
    model
        Physical model with its current atomic state.
    inputs
        Geometry, atom types and conditions of the batch. The graph
        records the ownership of each frame and its selected images.
        Atomic conditions and magnetic moments use the physical atom
        axis, including halo rows. A virtual-site model has two graph
        nodes per physical atom.
    do_atomic_virial
        Whether to also return the per-atom virial ``<var>_derv_c``.
        Single-hop relative graphs require no redistribution. Multihop
        and Cartesian site-centered decompositions use three moment
        pullbacks per component and retain their parameter dependence
        when the requested response participates in training.
    comm_dict
        Row exchange or a local image mapping keyed by ``owner_index``.
        Virtual sites exchange both sites on a single physical atom row.
    topologies
        The topologies the atomic model declares by
        ``required_topologies()``, built on the node axis of the
        graph. The geometry fields every topology names in its
        ``LEAVES`` become autograd leaves next to ``edge_vec``, and
        force and virial include their pullbacks. ``None`` (default)
        for models declaring none.
    hvp_probes
        Cartesian directions with shape (N, 3, K) for a scalar energy.
        Each column receives a Hessian-vector product on the node axis.
    compute_virial
        Whether to assemble virials from coordinate derivatives.
        Fused energy-force operators may produce them unconditionally.
    hessian_layout
        Compact-to-rectangular node indices and the padded number of
        atoms per frame. Requests the full Cartesian Hessian in the
        original rectangular layout.
    request
        Public fields needed by the caller. The default requests all fields.
    fields
        Derivative selection when inference resolves it before building the graph.
    mat_draws
        Per-frame merge-aware training draws in learned-term order.

    Returns
    -------
    dict
        Flat model dict: ``<var>`` (N, *shape), ``<var>_redu``
        (nf, *shape), and -- for ``r_differentiable`` outputs --
        ``<var>_derv_r`` (N, *shape, 3), ``<var>_derv_c_redu``
        (nf, *shape, 9), and -- when ``do_atomic_virial`` --
        ``<var>_derv_c`` (N, *shape, 9).
    """
    if sites_fn is None:
        from deepmd.execution.kernels.matching.operations import (
            choose,
        )

        sites_fn = model.atomic_model.bind_functions(choose)
    graph, spin = inputs.graph, inputs.spin
    atype = xp_type_indices(inputs.atype)
    if atype is not inputs.atype:
        inputs = inputs._replace(atype=atype)
    if inputs.charge_spin is not None and not model.get_dim_chg_spin():
        # A fused evaluator reads the tables without calling the descriptor.
        inputs = inputs._replace(
            charge_spin=bind_model_charge_spin(
                model.atomic_model, graph.n_node.shape[0], inputs.charge_spin
            )
        )
    if topologies and comm_dict is not None:
        raise NotImplementedError(
            "Long-range topologies require complete systems on a single domain."
        )
    if graph.coord is not None or topologies:
        check_owned_frames(
            graph.n_node,
            graph.n_local,
            topologies=topologies if graph.coord is None else None,
        )
    definition = model.atomic_output_def()
    if fields is None:
        fields = definition.request(
            request,
            model.output_kind,
            second_derivatives=hvp_probes is not None or hessian_layout is not None,
            do_atomic_virial=do_atomic_virial,
            compute_virial=compute_virial,
            magnetic=spin is not None,
        )
    has_grad_input = (
        not model.training
        and torch.is_grad_enabled()
        and (
            parameter_gradients_enabled()
            or has_differentiable_input(
                inputs.tensor_args(),
                topologies,
                hvp_probes,
                detach_topology_leaves=fields.spatial,
            )
        )
    )
    if (
        not model.training
        and not has_grad_input
        and graph.selection is None
        and graph.coord is None
        and definition.is_energy()
        and fields.force
        and not fields.second
        and fused_energy_force_enabled()
    ):
        fused = _fused_energy_force_graph(model, graph, atype, fields, spin)
        if fused is not None:
            return fused
    if topologies and fields.spatial:
        topologies = releaf_topologies(topologies)

    # A geometric derivative needs a local autograd tape even when the
    # caller only consumes values. The tape must include the binding of
    # image endpoints and the displacement of virtual spin sites.
    local_grad = not torch.is_grad_enabled() and fields.needs_derivatives
    higher_order = fields.second or (has_grad_input and fields.needs_derivatives)
    with (
        torch.enable_grad() if local_grad else nullcontext(),
        MatmulPrecisionPolicy(
            enable_tf32=False,
            device=graph.edge_vec.device,
            eval_precision="highest",
        ).projected("exact")
        if higher_order
        else nullcontext(),
    ):
        exchange = HostExchange(comm_dict) if isinstance(comm_dict, dict) else comm_dict
        prediction = _predict_atoms(
            model, inputs, fields, request, exchange, topologies, mat_draws, sites_fn
        )
        values = prediction.values
        if fields.needs_reduction:
            values = fit_output_to_model_output_graph(
                values,
                definition,
                prediction.graph,
                coordinate_virial=prediction.coordinate_virial,
                do_atomic_virial=fields.atom_virial,
                create_graph=(model.training or has_grad_input) and not local_grad,
                hvp_probes=hvp_probes,
                hessian_layout=hessian_layout,
                compute_virial=fields.virial,
                spin_leaf=prediction.spin if fields.magnetic else None,
                compute_force=fields.force,
                node_capacity=prediction.node_capacity,
                topologies=topologies,
            )
    if local_grad:
        return {name: value.detach() for name, value in values.items()}
    return values
