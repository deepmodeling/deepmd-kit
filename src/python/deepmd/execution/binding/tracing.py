# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symbolic traces of graph models with live parameter bindings."""

import json
from contextlib import (
    nullcontext,
)
from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.composition.evaluation.model import (
    model_output_kind,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.site import (
    BaseAtomicModel,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    ContactClamp as ContactClampDP,
)
from deepmd.dpmodel.nn.layers.network import (
    layer_operations,
)
from deepmd.execution.binding.evaluator import (
    select_values,
)
from deepmd.execution.binding.samples import (
    build_graph_sample,
)
from deepmd.execution.compile.capture import (
    TensorProgram,
    has_module_hooks,
    topology_inputs,
)
from deepmd.execution.compile.fx import (
    stop_gradient,
)
from deepmd.execution.compile.state import (
    StateSlot,
    bind_state,
)
from deepmd.execution.geometry.frames import (
    GraphCall,
    GraphInputs,
)
from deepmd.execution.geometry.topology import (
    unflatten_topologies,
)
from deepmd.execution.kernels.matching.compact import (
    ModelParts,
    has_portable_long_range,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.composition.evaluation.computation import (
        DirectValues,
    )
    from deepmd.dpmodel.neighbor.topology.requirements import (
        Topology,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )


class GraphArguments:
    """Pack a compiled call and record the positions of its FX placeholders.

    The graph keeps its optional slots. Counts and directions occupy a slot
    only when requested. Live task state follows all batch-dependent inputs.
    """

    def __init__(
        self,
        graph: tuple[torch.Tensor | None, ...],
        topologies: dict[str, "Topology"],
        *,
        n_global: torch.Tensor | None,
        directions: torch.Tensor | None,
        detach_topology_leaves: bool = False,
        mat_draws: tuple[torch.Tensor | None, ...] | None = None,
    ) -> None:
        data = [
            *graph,
            *topology_inputs(topologies, detach_leaves=detach_topology_leaves),
        ]
        self.graph = slice(0, len(graph))
        self.topologies = slice(len(graph), len(data))
        self.global_arg = None
        if n_global is not None:
            self.global_arg = len(data)
            data.append(n_global)
        self.direction_arg = None
        if directions is not None:
            self.direction_arg = len(data)
            data.append(directions)
        self.mat_draws = None
        if mat_draws is not None:
            self.mat_draws = slice(len(data), len(data) + len(mat_draws))
            data.extend(mat_draws)
        self.state = slice(len(data), None)
        self.data = tuple(data)

    def tensor_args(
        self, state: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor | None, ...]:
        """Bind the task's current state at the point of invocation."""
        return self.data + state


def needs_joint_trace(model: torch.nn.Module) -> bool:
    """Identify equations without a matching portable implementation.

    Inheriting a structure signature allows an extension to share weights.
    It does not establish that two tasks use the same equation or that
    parameter derivatives can be reconstructed from a forward trace.
    """
    from deepmd.dpmodel.composition.evaluation.selection import (
        BUILTIN_ATOMIC_MODELS,
        BUILTIN_MODELS,
    )

    if type(model) not in BUILTIN_MODELS:
        return True
    for term in model.modules():
        if has_module_hooks(term):
            return True
        if not isinstance(term, BaseAtomicModel):
            continue
        if type(term) not in BUILTIN_ATOMIC_MODELS:
            return True
        if not isinstance(term, DPAtomicModel):
            continue
        if not term.has_builtin_components():
            return True
        if term.long_range is not None and not has_portable_long_range(term.long_range):
            return True
    return False


def _component_key(component: torch.nn.Module) -> tuple:
    """Compare declared static operations without serializing live weights."""
    signature = getattr(component, "equation_signature", None) or getattr(
        component, "structure_signature", None
    )
    if signature is None:
        return type(component), id(component)
    return type(component), json.dumps(signature(), sort_keys=True)


def _descriptor_key(descriptor: torch.nn.Module) -> tuple:
    """Compare each child's operations and the radii applied by its parent."""
    if isinstance(descriptor, DescrptHybrid):
        return (
            type(descriptor),
            descriptor.block_rcut,
            tuple(_descriptor_key(child) for child in descriptor.descrpt_list),
        )
    return _component_key(descriptor), layer_operations(descriptor)


def model_structure_key(model: torch.nn.Module) -> tuple[Any, ...]:
    """Identify energy branches that can share the same compiled lower.

    The spin masks, cutoff schedule, reference convention and analytical
    terms can change the operations recorded by FX. Registered tensors
    read by those operations enter as live inputs.
    Only the plain sum of one learned model and an analytical potential can
    share a composition trace. Other combinations keep separate traces.
    """
    atomic = getattr(model, "atomic_model", None)
    if atomic is None or model_output_kind(model) != "ener":
        return (id(model),)
    parts = ModelParts.resolve(atomic)
    if parts is None:
        return (id(model),)
    learned, pair = parts
    if needs_joint_trace(model):
        return (id(model),)
    desc, fitting = learned.descriptor, learned.fitting_net
    leaves = tuple(desc.iter_leaf_descriptors())

    # Exclusions can change both the input masks and kernel selection.
    # Compressed descriptors can read a snapshot of their contact tables.
    if (
        atomic.atom_exclude_types
        or atomic.pair_exclude_types
        or getattr(fitting, "exclude_types", None)
        or any(
            getattr(leaf, "exclude_types", None) or getattr(leaf, "compress", False)
            for leaf in leaves
        )
    ):
        return (id(model),)

    composition = ()
    if learned is not atomic:
        if pair is None:
            return (id(model),)
        composition = (
            tuple(type(child) for child in atomic.models),
            pair.mode,
            pair.precision,
            pair.truncation,
            tuple(pair.type_map),
        )
    contact_clamps = tuple(
        (name, module.inner, module.support, tuple(module.type_map))
        for name, module in desc.named_modules()
        if isinstance(module, ContactClampDP)
    )
    # A hybrid can reuse a weight in several slots. The unique parameter
    # list alone cannot distinguish (A, A, B) from (A, B, A).
    parameters = tuple(
        (path, id(value))
        for path, value in model.named_parameters(remove_duplicate=False)
        if value.requires_grad
    )
    return (
        model.has_spin(),
        model_uses_bounded_neighbors(model),
        _descriptor_key(desc),
        _component_key(fitting),
        parameters or (id(model),),
        getattr(fitting, "zero_reference_mask", ()),
        fitting.vacuum_ref,
        fitting.needs_vacuum_descriptor(),
        id(learned.long_range),
        type(model),
        composition,
        contact_clamps,
    )


@torch.inference_mode(False)
def model_program(
    call: GraphCall,
    inputs: GraphInputs,
    *,
    slots: tuple[StateSlot, ...],
    state: tuple[torch.Tensor, ...],
    joint: bool,
    topology_names: tuple[str, ...],
    probes: torch.Tensor | None = None,
    mat_draws: tuple[torch.Tensor | None, ...] | None = None,
    compute_hessian: bool = False,
    mesh_regimes: tuple[str, ...] = (),
    input_precision: torch.dtype | None = None,
) -> TensorProgram:
    """Prepare a live model with independent frame, node and edge axes.

    The batch determines the device, precision and optional input fields.
    A representative geometry keeps dynamic dimensions independent
    of model widths and of accidental equalities in the current batch.

    Parameters
    ----------
    call
        The live model, selected tensor outputs and bound derivative contract.
    inputs
        Graph fields bound to the current physical batch.
    slots
        Explicit state bindings for a joint trace.
    state
        Registered tensors in the bound task slot order.
    joint
        Whether to differentiate the original function before lowering.
    topology_names
        Topologies in positional order.
    probes
        Coordinate directions with shape (N, 3, K) for projected derivatives.
    mat_draws
        Per-frame merge-aware training draws in learned-term order.
    compute_hessian
        Whether to vectorize the traced pullback over the Cartesian basis.
    mesh_regimes
        PME regime of each grid group in the trace.
    input_precision
        Original coordinate precision for models that restore output dtypes.
    """
    model = call.model
    geometry = inputs.graph
    trace_device = geometry.edge_vec.device
    probe_count = 0 if probes is None else probes.shape[-1]
    if compute_hessian:
        probe_count = 1
    selection = geometry.selection
    coord = selection.centers if selection is not None else geometry.coord
    sample = build_graph_sample(
        model,
        dtype=geometry.edge_vec.dtype if coord is None else coord.dtype,
        edge_dtype=geometry.edge_vec.dtype,
        device=trace_device,
        canonicalize=(
            geometry.n_local is not None
            if geometry.selection is not None or geometry.coord is not None
            else geometry.destination_row_ptr is not None
        ),
        want_fparam=inputs.fparam is not None,
        want_aparam=inputs.aparam is not None,
        want_charge_spin=inputs.charge_spin is not None,
        want_spin=inputs.spin is not None,
        topology_names=topology_names,
        task_state=state,
        num_probes=probe_count,
        mesh_regimes=mesh_regimes,
    )
    limit = selection.limit if selection is not None else None
    counts = None
    if geometry.n_global is not None:
        counts = sample.inputs.graph.n_node.to(geometry.n_global.dtype).clone()
    sample_directions = None
    if probe_count:
        # Virtual sites share a Cartesian direction with their physical owner.
        directions = geometry.edge_vec if probes is None else probes
        sample_directions = directions.new_ones((sample.coord.shape[0], 3, probe_count))
    arguments = GraphArguments(
        sample.inputs.tensor_args(),
        sample.topologies,
        n_global=counts,
        directions=sample_directions,
        mat_draws=tuple(
            draw.new_empty(sample.inputs.graph.n_node.shape)
            if draw is not None
            else None
            for draw in mat_draws
        )
        if mat_draws is not None
        else None,
    )

    preserve_holes = selection is not None and selection.preserve_holes
    molecular = geometry.coord is not None
    sorted_edges = geometry.destination_sorted

    def fn(
        *values: torch.Tensor | None,
    ) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], torch.Tensor]:
        graph = GraphInputs.from_tensor_args(
            values[arguments.graph],
            limit=limit,
            preserve_holes=preserve_holes,
            molecular=molecular,
            destination_sorted=sorted_edges,
        )
        topologies = unflatten_topologies(
            topology_names, values[arguments.topologies], mesh_groups=len(mesh_regimes)
        )
        probes = (
            values[arguments.direction_arg]
            if arguments.direction_arg is not None
            else None
        )
        n_global = (
            values[arguments.global_arg] if arguments.global_arg is not None else None
        )
        with bind_state(slots, values[arguments.state]) if joint else nullcontext():
            result = graph.evaluate(
                model,
                topologies,
                probes,
                request=call.request,
                fields=call.fields,
                sites=call.sites,
                mat_draws=values[arguments.mat_draws]
                if arguments.mat_draws is not None
                else None,
                do_atomic_virial=call.fields.atom_virial,
                n_global=n_global,
                input_precision=input_precision,
            )
            if call.gradients is not None and torch.is_grad_enabled():
                result = {
                    name: value if name in call.gradients else stop_gradient(value)
                    for name, value in result.items()
                }
            if compute_hessian:
                return result, result.pop("hvp").squeeze(-1)
            return result

    return TensorProgram(
        fn,
        arguments.tensor_args(state) if joint else arguments.data,
        captured_state=() if joint else state,
        joint=joint,
        direction_arg=arguments.direction_arg if compute_hessian else None,
        bounded=selection is not None,
    )


def compile_callable(evaluate: "Evaluator") -> "Evaluator":
    """Attach a lazy graph compiler to the selected source calculation."""
    from deepmd.execution.binding.executor import (
        ModelExecutor,
    )

    if evaluate.plan is None:
        from deepmd.execution.response.differentiate import (
            frame_response,
        )

        request = evaluate.request
        responses = evaluate.responses
        differentiate = responses.source is not None
        operation = frame_response if differentiate else evaluate.computation.compute
        outputs = tuple(
            name
            for name in request.outputs
            if request.step is None or name != responses.hvp
        )

        def program(*args: Any, **kwargs: Any) -> "DirectValues":
            values = operation(*args, **kwargs)
            if differentiate and not kwargs["center"]:
                # Displaced forces supply the finite-difference HVP outside the trace.
                return values
            # AOTAutograd supplies zero cotangents for unused differentiable
            # returns. Exclude internal sources and stop unrequested gradients
            # before it records dependencies on otherwise unused parameters.
            return replace(
                values,
                outputs=select_values(
                    values.outputs, outputs, request.parameter_gradients
                ),
                features=select_values(
                    values.features, request.features, request.feature_gradients
                ),
            )

        compiled = torch.compile(program, fullgraph=True, isolate_recompiles=True)
        if differentiate:
            # An already compiled energy would require a double backward
            # for force supervision. Trace its internal pullbacks first.
            trace_gradients = torch._dynamo.config.patch(trace_autograd_ops=True)
            return replace(evaluate, frame_program=trace_gradients(compiled))
        return replace(
            evaluate,
            computation=replace(evaluate.computation, compute=compiled),
        )
    return replace(evaluate, executor=ModelExecutor(evaluate.model))
