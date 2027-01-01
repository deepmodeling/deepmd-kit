# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symbolic traces of graph models with live parameter bindings."""

import json
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.atomic_model import (
    BaseAtomicModel,
    DPAtomicModel,
)
from deepmd.dpmodel.descriptor.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.model.base_model import (
    model_output_kind,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.neighbor.contact_clamp import ContactClamp as ContactClampDP
from deepmd.dpmodel.neighbor.graph import (
    unflatten_topologies,
)
from deepmd.dpmodel.output_def import (
    OutputRequest,
)
from deepmd.execution.contract import (
    ModelParts,
    has_portable_components,
    has_portable_long_range,
)
from deepmd.execution.layers.network import (
    layer_operations,
)
from deepmd.execution.programs.compiler import (
    StateSlot,
    TensorProgram,
    bind_state,
    has_module_hooks,
    module_slots,
    slot_values,
    topology_inputs,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
)
from deepmd.execution.programs.samples import (
    build_graph_sample,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )


class GraphArguments:
    """Pack a compiled call and record the positions of its FX placeholders.

    The graph keeps its optional slots. Counts and directions occupy a slot
    only when requested. Live buffers follow all batch-dependent inputs.
    """

    def __init__(
        self,
        graph: tuple[torch.Tensor | None, ...],
        topologies: dict[str, "Topology"],
        *,
        n_global: torch.Tensor | None,
        directions: torch.Tensor | None,
        detach_topology_leaves: bool = False,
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
    if type(model) not in getattr(model, "_implementations", {}).values():
        return True
    for term in model.modules():
        if has_module_hooks(term):
            return True
        if not isinstance(term, BaseAtomicModel):
            continue
        if type(term) not in term._implementations.values():
            return True
        if not isinstance(term, DPAtomicModel):
            continue
        if not has_portable_components(term):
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
    return (
        _component_key(descriptor),
        layer_operations(descriptor),
        getattr(descriptor, "use_amp_infer", False),
    )


def model_structure_key(model: torch.nn.Module) -> tuple[Any, ...]:
    """Identify energy branches that can share the same compiled lower.

    FX captures parameter objects, the spin masks and cutoff schedule,
    the reference convention, and analytical terms. Contact edges, vacuum
    conditions and biases enter as live inputs. A composition that is
    not a plain sum of one learned model and an analytical potential keeps
    its own graph, since its weights and type mappings affect the trace.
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


# A bias adjustment can replace a tensor even in a single-task model. A
# composition can carry statistics on both the parent and its learned child.
_TASK_BUFFER_NAMES = frozenset(
    {
        "out_bias",
        "out_std",
        "bias_atom_e",
        "case_embd",
        "vacuum_charge_spin",
        "vacuum_spin",
        "reference_charge_spin",
    }
)


def branch_buffer_paths(models: tuple[torch.nn.Module, ...]) -> frozenset[str]:
    """Find buffers that are not aliases across the candidate branches."""
    if len(models) < 2:
        return frozenset()
    bindings = [dict(model.named_buffers(remove_duplicate=False)) for model in models]
    return frozenset(
        name
        for name in set().union(*bindings)
        if any(branch.get(name) is not bindings[0].get(name) for branch in bindings[1:])
    )


def task_slots(
    model: torch.nn.Module,
    *,
    joint: bool,
    branch_paths: frozenset[str] = frozenset(),
) -> tuple[StateSlot, ...]:
    """Bind task-local buffers and all inputs of a joint derivative trace."""
    if joint:
        return module_slots(model)[0]
    result = []
    for path, module in model.named_modules():
        for name, _ in module.named_buffers(recurse=False, remove_duplicate=False):
            qualified = f"{path}.{name}" if path else name
            if (
                name in _TASK_BUFFER_NAMES
                or qualified in branch_paths
                or (isinstance(module, ContactClampDP) and name in ("edges", "start"))
            ):
                result.append(StateSlot(qualified, module._buffers, name))
    return tuple(result)


task_values = slot_values


@torch.inference_mode(False)
def model_program(
    model: torch.nn.Module,
    inputs: GraphInputs,
    *,
    slots: tuple[StateSlot, ...],
    joint: bool,
    probes: torch.Tensor | None = None,
    n_global: torch.Tensor | None = None,
    compute_hessian: bool = False,
    do_atomic_virial: bool = False,
    topology_names: tuple[str, ...] | None = None,
    mesh_regime: str | None = None,
    request: frozenset[str] | None = None,
    fields: OutputRequest | None = None,
    input_precision: torch.dtype | None = None,
) -> TensorProgram:
    """Prepare a live model with independent frame, node and edge axes.

    The batch determines device, precision, optional fields and the derivative
    contract. A representative geometry keeps dynamic dimensions independent
    of model widths and of accidental equalities in the current batch.

    Parameters
    ----------
    model
        The task model in the mode to trace.
    inputs
        Graph fields bound to the current physical batch.
    slots
        Task state promoted to FX placeholders.
    joint
        Whether to differentiate the original function before lowering.
    probes
        Coordinate directions with shape (N, 3, K) for projected derivatives.
    n_global
        Global counts with shape (nf,) when the readout uses them.
    compute_hessian
        Whether to vectorize the traced pullback over the Cartesian basis.
    do_atomic_virial
        Whether to return the per-atom virial.
    topology_names
        Topologies in positional order. Defaults to the model declaration.
    mesh_regime
        PME regime determining the shape of the synthetic mesh.
    request
        Public fields selected before tracing the requested derivatives.
    fields
        Resolved physical derivative contract for this trace.
    input_precision
        Original coordinate precision for models that restore output dtypes.
    """
    if fields is None:
        fields = model.atomic_output_def().request(
            request,
            model_output_kind(model),
            do_atomic_virial=do_atomic_virial,
            magnetic=inputs.spin is not None,
            second_derivatives=compute_hessian or probes is not None,
        )
    geometry = inputs.graph
    trace_device = geometry.edge_vec.device
    state = task_values(slots)
    if topology_names is None:
        topology_names = tuple(model.atomic_model.required_topologies())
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
        task_buffers=state,
        num_probes=probe_count,
        mesh_regime=mesh_regime,
    )
    limit = selection.limit if selection is not None else None
    counts = None
    if n_global is not None:
        counts = sample.inputs.graph.n_node.to(n_global.dtype).clone()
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
        topologies = unflatten_topologies(topology_names, values[arguments.topologies])
        probes = (
            values[arguments.direction_arg]
            if arguments.direction_arg is not None
            else None
        )
        n_global = (
            values[arguments.global_arg] if arguments.global_arg is not None else None
        )
        with bind_state(slots, values[arguments.state]):
            result = graph.evaluate(
                model,
                topologies,
                probes,
                request=request,
                fields=fields,
                do_atomic_virial=do_atomic_virial,
                n_global=n_global,
                input_precision=input_precision,
            )
            if compute_hessian:
                return result, result.pop("hvp").squeeze(-1)
            return result

    return TensorProgram(
        fn,
        arguments.tensor_args(state),
        joint=joint,
        direction_arg=arguments.direction_arg if compute_hessian else None,
        bounded=selection is not None,
    )
