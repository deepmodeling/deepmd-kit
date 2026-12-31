# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symbolic traces of graph models with live parameter bindings."""

import json
from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.model.base_model import (
    model_output_kind,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.neighbor.contact_clamp import ContactClamp as ContactClampDP
from deepmd.dpmodel.neighbor.graph import (
    unflatten_topologies,
)
from deepmd.dpmodel.output_def import (
    get_hessian_name,
)
from deepmd.execution.graph import (
    GraphInputs,
)
from deepmd.execution.layers.network import (
    layer_operations,
)
from deepmd.execution.programs.compiler import (
    compile_lower,
    topology_inputs,
)
from deepmd.execution.programs.contract import (
    ModelParts,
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
    ) -> None:
        data = [*graph, *topology_inputs(topologies)]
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
        self.buffers = slice(len(data), None)
        self.data = tuple(data)

    def tensor_args(
        self, buffers: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor | None, ...]:
        """Bind the task's current buffers at the point of invocation."""
        return self.data + buffers


class TaskBuffer(NamedTuple):
    """One compiled input identified by path, with its live module binding."""

    path: str
    owner: torch.nn.Module
    name: str


def _component_key(component: torch.nn.Module) -> tuple:
    """Compare declared static operations without serializing live weights."""
    signature = getattr(component, "structure_signature", None)
    if signature is None:
        return type(component), id(component)
    return type(component), json.dumps(signature(), sort_keys=True)


def model_structure_key(model: torch.nn.Module) -> tuple[Any, ...]:
    """Identify energy branches that can share the same compiled lower.

    FX captures parameter objects, the spin masks and cutoff schedule,
    the reference convention, and analytical terms. Contact edges and
    fitting and atomic biases enter as live inputs. A composition that is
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
    block_cutoffs = tuple(
        (name, tuple(module.block_rcut))
        for name, module in desc.named_modules()
        if hasattr(module, "block_rcut")
    )
    contact_clamps = tuple(
        (name, module.inner, module.support, tuple(module.type_map))
        for name, module in desc.named_modules()
        if isinstance(module, ContactClampDP)
    )
    reference_conditions = tuple(
        (name, tuple(condition.flatten().tolist()))
        for name, condition in learned.vacuum_conditions().items()
    )
    # Each hybrid child owns its own switching function and activation.
    # A shared parameter can enter different formulas in different tasks.
    equations = tuple(
        (
            _component_key(leaf),
            layer_operations(leaf),
            getattr(leaf, "spin_mode", None),
            tuple(getattr(leaf, "use_spin", None) or ()),
            getattr(leaf, "use_amp_infer", False),
        )
        for leaf in leaves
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
        type(desc),
        equations,
        _component_key(fitting),
        parameters or (id(model),),
        tuple(getattr(fitting, "remove_vaccum_contribution", None) or ()),
        fitting.vacuum_ref,
        fitting.needs_vacuum_descriptor(),
        reference_conditions,
        id(learned.long_range),
        type(model),
        composition,
        block_cutoffs,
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


def task_buffers(
    model: torch.nn.Module,
    branch_paths: frozenset[str] = frozenset(),
) -> tuple[TaskBuffer, ...]:
    """Bind replaceable and branch-local tensors to their original module slots."""
    result = []
    for path, module in model.named_modules():
        for name, _ in module.named_buffers(recurse=False, remove_duplicate=False):
            qualified = f"{path}.{name}" if path else name
            if (
                name in _TASK_BUFFER_NAMES
                or qualified in branch_paths
                or (isinstance(module, ContactClampDP) and name in ("edges", "start"))
            ):
                result.append(TaskBuffer(qualified, module, name))
    return tuple(result)


def task_buffer_values(buffers: tuple[TaskBuffer, ...]) -> tuple[torch.Tensor, ...]:
    """Read the active branch after contact observation and bias updates."""
    return tuple(buf.owner._buffers[buf.name] for buf in buffers)


@contextmanager
def _trace_task_buffers(
    buffers: tuple[TaskBuffer, ...], values: tuple[torch.Tensor, ...]
) -> Iterator[None]:
    """Bind FX inputs to the same module slots that supply runtime values."""
    originals = task_buffer_values(buffers)
    try:
        for buf, value in zip(buffers, values, strict=True):
            buf.owner._buffers[buf.name] = value
        yield
    finally:
        for buf, value in zip(buffers, originals, strict=True):
            buf.owner._buffers[buf.name] = value


@torch.inference_mode(False)
def compile_graph(
    model: torch.nn.Module,
    inputs: GraphInputs,
    *,
    task_buffers: tuple[TaskBuffer, ...] = (),
    probes: torch.Tensor | None = None,
    n_global: torch.Tensor | None = None,
    compute_hessian: bool = False,
    do_atomic_virial: bool = False,
    topology_names: tuple[str, ...] | None = None,
    mesh_regime: str | None = None,
    request: frozenset[str] | None = None,
    input_precision: torch.dtype | None = None,
) -> torch.nn.Module:
    """Trace a live model with independent frame, node and edge axes.

    The batch determines device, precision, optional fields and the derivative
    contract. A representative geometry keeps dynamic dimensions independent
    of model widths and of accidental equalities in the current batch.

    Parameters
    ----------
    model
        The task model in the mode to trace.
    inputs
        Graph fields bound to the current physical batch.
    task_buffers
        Per-task buffers promoted to FX placeholders.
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
    input_precision
        Original coordinate precision for models that restore output dtypes.
    """
    geometry = inputs.graph
    trace_device = geometry.edge_vec.device
    # Distinct task slots may alias in the first branch only. Independent
    # views keep every FX placeholder live without copying tensor storage.
    task_buf_vals_trace = tuple(t.detach() for t in task_buffer_values(task_buffers))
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
        task_buffers=task_buf_vals_trace,
        num_probes=probe_count,
        mesh_regime=mesh_regime,
    )
    # FX records casts, including those between position and edge precision.
    graph_fields = tuple(
        value.to(source.dtype) if value is not None and source is not None else None
        for value, source in zip(
            sample.inputs.tensor_args(), inputs.tensor_args(), strict=True
        )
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
        graph_fields,
        sample.topologies,
        n_global=counts,
        directions=sample_directions,
    )

    def fn(
        *values: torch.Tensor | None,
    ) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], torch.Tensor]:
        graph = GraphInputs.from_tensor_args(
            values[arguments.graph],
            limit=limit,
            preserve_holes=selection is not None and selection.preserve_holes,
            molecular=geometry.coord is not None,
            destination_sorted=geometry.destination_sorted,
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
        with _trace_task_buffers(task_buffers, values[arguments.buffers]):
            result = graph.evaluate(
                model,
                topologies,
                probes,
                request=request,
                do_atomic_virial=do_atomic_virial,
                n_global=n_global,
                input_precision=input_precision,
            )
            if compute_hessian:
                product = result.pop("hvp").squeeze(-1)
                if input_precision is not None:
                    # A basis column has the precision of the Hessian it represents.
                    name = get_hessian_name("energy")
                    product = model._output_type_cast({name: product}, input_precision)[
                        name
                    ]
                return result, product
            return result

    return compile_lower(
        fn,
        arguments.tensor_args(task_buf_vals_trace),
        device=trace_device,
        training=model.training,
        direction_arg=arguments.direction_arg if compute_hessian else None,
        bounded=selection is not None,
    )
