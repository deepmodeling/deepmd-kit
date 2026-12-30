# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symbolic traces of graph models with live parameter bindings."""

from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from typing import (
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.model.base_model import (
    model_output_kind,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
)
from deepmd.dpmodel.neighbor.contact_clamp import ContactClamp as ContactClampDP
from deepmd.dpmodel.neighbor.graph import (
    flatten_topologies,
    unflatten_topologies,
)
from deepmd.execution.graph import (
    GraphInputs,
)
from deepmd.execution.programs.capabilities import (
    check_graph_trace_torch_version,
    check_mesh_compile_torch_version,
)
from deepmd.execution.programs.compiler import (
    compile_lower,
)
from deepmd.execution.programs.fx import (
    graph_decompositions,
)
from deepmd.execution.programs.samples import (
    build_graph_sample,
)


class TaskBuffer(NamedTuple):
    """One compiled input identified by path, with its live module binding."""

    path: str
    owner: torch.nn.Module
    name: str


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
    parts = atomic.fused_decomposition()
    if parts is None or parts[0] is None:
        return (id(model),)
    learned, pair = parts
    desc, fitting = learned.descriptor, learned.fitting_net

    # Exclusions can change both the input masks and kernel selection.
    # Compressed descriptors can read a snapshot of their contact tables.
    if (
        atomic.atom_exclude_types
        or atomic.pair_exclude_types
        or getattr(desc, "exclude_types", None)
        or getattr(fitting, "exclude_types", None)
        or getattr(desc, "compress", False)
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
    # Hybrid descriptors aggregate the outer radius and selection widths.
    # Their children still trace each of their own switching functions.
    neighborhoods = tuple(
        (
            type(leaf),
            leaf.get_rcut(),
            leaf.get_rcut_smth(),
            () if leaf.requires_full_neighbor_list() else tuple(leaf.get_sel()),
            getattr(leaf, "use_amp", False),
            getattr(leaf, "use_amp_infer", False),
        )
        for leaf in desc.iter_leaf_descriptors()
    )
    return (
        model.has_spin(),
        model_uses_bounded_neighbors(model),
        tuple(getattr(desc, "use_spin", None) or ()),
        type(desc),
        neighborhoods,
        type(fitting),
        tuple(map(id, desc.parameters())) or (id(desc),),
        tuple(map(id, fitting.parameters())) or (id(fitting),),
        tuple(getattr(fitting, "remove_vaccum_contribution", None) or ()),
        fitting.vacuum_ref,
        fitting.needs_vacuum_descriptor(),
        reference_conditions,
        id(learned.long_range),
        type(model),
        composition,
        block_cutoffs,
        contact_clamps,
        tuple(map(id, branch_local_parameters(model))),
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
    compile_opts: dict[str, Any] | None = None,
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
    compile_opts
        Inductor options overriding the defaults.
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
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    geometry = inputs.graph
    trace_device = geometry.edge_vec.device
    check_graph_trace_torch_version(model)
    check_mesh_compile_torch_version(model, trace_device)
    task_buf_vals_trace = task_buffer_values(task_buffers)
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
    arguments = tuple(
        value.to(source.dtype) if value is not None and source is not None else None
        for value, source in zip(
            sample.inputs.tensor_args(), inputs.tensor_args(), strict=True
        )
    )
    limit = selection.limit if selection is not None else None
    topology_values = flatten_topologies(sample.topologies)
    counts = ()
    if n_global is not None:
        counts = (sample.inputs.graph.n_node.to(n_global.dtype).clone(),)
    topology_end = len(arguments) + len(topology_values)
    direction_arg = topology_end + len(counts)
    sample_directions = ()
    if probe_count:
        # Virtual sites share a Cartesian direction with their physical owner.
        directions = geometry.edge_vec if probes is None else probes
        sample_directions = (
            directions.new_ones((sample.coord.shape[0], 3, probe_count)),
        )

    def fn(
        *values: torch.Tensor | None,
    ) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], torch.Tensor]:
        graph = GraphInputs.from_tensor_args(
            values[: len(arguments)],
            limit=limit,
            preserve_holes=selection is not None and selection.preserve_holes,
            molecular=geometry.coord is not None,
            destination_sorted=geometry.destination_sorted,
        )
        topologies = unflatten_topologies(
            topology_names, values[len(arguments) : topology_end]
        )
        probes = values[direction_arg] if probe_count else None
        task_buf_vals = values[direction_arg + len(sample_directions) :]
        with _trace_task_buffers(task_buffers, task_buf_vals):
            result = graph.evaluate(
                model,
                topologies,
                probes,
                request=request,
                do_atomic_virial=do_atomic_virial,
                n_global=values[topology_end] if counts else None,
                input_precision=input_precision,
            )
            if compute_hessian:
                product = result.pop("hvp").squeeze(-1)
                return result, product
            return result

    traced_lower = make_fx(
        fn,
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
        decomposition_table=graph_decompositions(
            compute_hessian=compute_hessian,
            bounded=selection is not None,
        ),
    )(*arguments, *topology_values, *counts, *sample_directions, *task_buf_vals_trace)

    # Dynamic edge-to-frame reductions use scalar indices that Inductor's
    # CPU vectorizer cannot lower as a vector scatter.
    options = {"cpp.simdlen": 0}
    if trace_device.type == "cpu":
        if model.training:
            # Peak-memory scheduling can read a node gradient after its zero
            # fill but before index_add accumulates the edge contributions.
            options["reorder_for_peak_memory"] = False
        if compute_hessian:
            # With a fixed single thread, CPU Inductor can fuse the read of a
            # batched scatter result with its zero fill, before the accumulation.
            # Dynamic threading keeps scatter-add as an ordered ATen reduction.
            options["cpp.dynamic_threads"] = True
    return compile_lower(
        traced_lower,
        compile_opts,
        extra_options=options,
        direction_arg=direction_arg if compute_hessian else None,
    )
