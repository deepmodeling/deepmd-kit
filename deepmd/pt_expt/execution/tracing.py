# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symbolic traces of graph and neighbor-list models with live parameter bindings."""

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
)
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
)
from deepmd.dpmodel.neighbor.contact_clamp import ContactClamp as ContactClampDP
from deepmd.dpmodel.neighbor.graph import (
    flatten_topologies,
    unflatten_topologies,
)
from deepmd.pt_expt.execution.capabilities import (
    check_graph_trace_torch_version,
    check_mesh_compile_torch_version,
)
from deepmd.pt_expt.execution.compat import (
    build_make_fx_decompositions,
    forbidden_dims_from_model,
    next_safe_prime,
    trace_pad_dim,
)
from deepmd.pt_expt.execution.compiler import (
    compile_lower,
    graph_decompositions,
)
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
    evaluate_nlist,
)
from deepmd.pt_expt.execution.samples import (
    build_graph_sample,
)
from deepmd.pt_expt.model.graph_lower import (
    model_uses_bounded_neighbors,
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
            tuple(leaf.get_sel()),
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
def compile_nlist(
    model: torch.nn.Module,
    ext_coord: torch.Tensor,
    ext_atype: torch.Tensor,
    ext_spin: torch.Tensor | None,
    nlist: torch.Tensor,
    mapping: torch.Tensor,
    fparam: torch.Tensor | None,
    aparam: torch.Tensor | None,
    compile_opts: dict[str, Any] | None = None,
    charge_spin: torch.Tensor | None = None,
    task_buffers: tuple[TaskBuffer, ...] = (),
    hessian_width: int | None = None,
    request: frozenset[str] | None = None,
    do_atomic_virial: bool = False,
) -> torch.nn.Module:
    """Trace and compile the extended-coordinate lower with dynamic batch axes.

    Parameters
    ----------
    model : torch.nn.Module
        The (uncompiled) model.
    ext_coord, ext_atype, ext_spin, nlist, mapping, fparam, aparam
        Sample tensors used to seed the symbolic tracer.
        ``ext_spin`` is present for virtual-atom spin models and follows the
        same extended-node axis as coordinates and atom types.
    compile_opts : dict or None
        User-supplied inductor options.  These are merged on top of the
        built-in defaults (user values take precedence).
    charge_spin : torch.Tensor or None
        Frame-level charge and spin conditioning used by the traced model.
    task_buffers : tuple of TaskBuffer
        Branch-local values passed as FX inputs, allowing structurally
        equivalent tasks to share the same graph.
    hessian_width
        Local atom slots per frame for a Cartesian Hessian.
    request
        Public fields selected before tracing the requested derivatives.
    do_atomic_virial
        Whether the lower also returns the per-atom virial.

    Returns
    -------
    compiled : torch.nn.Module
        The compiled ``forward_lower`` callable.
    """
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    # The model's current mode decides what gets traced, and the caller keys
    # the resulting graph by that same mode.  It matters inside
    # task_deriv_one: the autograd.grad that computes forces is decomposed
    # with create_graph=self.training, so a train-mode trace keeps the
    # double-backward the force loss needs to reach the weights, while an
    # eval-mode trace omits it.
    task_buf_vals_trace = task_buffer_values(task_buffers)

    def fn(
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        extended_spin: torch.Tensor | None,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        charge_spin: torch.Tensor | None,
        *task_buf_vals: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        extended_coord = extended_coord.detach().requires_grad_(True)
        with _trace_task_buffers(task_buffers, task_buf_vals):
            return evaluate_nlist(
                model,
                extended_coord,
                extended_atype,
                nlist,
                mapping,
                fparam,
                aparam,
                charge_spin,
                ext_spin=extended_spin,
                hessian_width=hessian_width,
                request=request,
                do_atomic_virial=do_atomic_virial,
            )

    # Equal sample dimensions receive the same FX symbol. The frame
    # count must remain independent of all model and neighborhood widths.
    forbidden = forbidden_dims_from_model(model, task_buf_vals_trace)
    forbidden.update((ext_coord.shape[1], ext_atype.shape[1], *nlist.shape[1:]))
    if charge_spin is not None:
        forbidden.add(charge_spin.shape[1])
    trace_nf = next_safe_prime(5, forbidden)
    sample = tuple(
        None if tensor is None else trace_pad_dim(tensor[:1], 0, trace_nf)
        for tensor in (
            ext_coord,
            ext_atype,
            ext_spin,
            nlist,
            mapping,
            fparam,
            aparam,
            charge_spin,
        )
    )

    traced_lower = make_fx(
        fn,
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
        decomposition_table=build_make_fx_decompositions(),
    )(*sample, *task_buf_vals_trace)

    return compile_lower(traced_lower, compile_opts)


@torch.inference_mode(False)
def compile_graph(
    model: torch.nn.Module,
    inputs: GraphInputs,
    *,
    compile_opts: dict[str, Any] | None = None,
    task_buffers: tuple[TaskBuffer, ...] = (),
    probes: torch.Tensor | None = None,
    n_global: torch.Tensor | None = None,
    destination_sorted: bool = False,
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
    destination_sorted
        Whether the graph edges are grouped by destination.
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

    trace_device = inputs.edge_vec.device
    check_graph_trace_torch_version(model)
    check_mesh_compile_torch_version(model, trace_device)
    task_buf_vals_trace = task_buffer_values(task_buffers)
    if topology_names is None:
        topology_names = tuple(model.atomic_model.required_topologies())
    probe_count = 0 if probes is None else probes.shape[-1]
    if compute_hessian:
        probe_count = 1
    coord = inputs.selection.centers if inputs.selection is not None else inputs.coord
    sample = build_graph_sample(
        model,
        dtype=inputs.edge_vec.dtype if coord is None else coord.dtype,
        edge_dtype=inputs.edge_vec.dtype,
        device=trace_device,
        canonicalize=(
            inputs.n_local is not None
            if inputs.selection is not None or inputs.coord is not None
            else inputs.destination_row_ptr is not None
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
    selection = inputs.selection
    limit = selection.limit if selection is not None else None
    topology_values = flatten_topologies(sample.topologies)
    counts = (
        () if n_global is None else (sample.inputs.n_node.to(n_global.dtype).clone(),)
    )
    topology_end = len(arguments) + len(topology_values)
    direction_arg = topology_end + len(counts)
    sample_directions = ()
    if probe_count:
        # Virtual sites share a Cartesian direction with their physical owner.
        directions = inputs.edge_vec if probes is None else probes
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
            molecular=inputs.coord is not None,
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
                destination_sorted=destination_sorted,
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
        decomposition_table=graph_decompositions(compute_hessian=compute_hessian),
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
