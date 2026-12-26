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

from deepmd.dpmodel.utils.neighbor_graph import (
    flatten_topologies,
    unflatten_topologies,
)
from deepmd.pt.utils.compile_compat import (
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
from deepmd.pt_expt.utils.env import (
    GLOBAL_PT_FLOAT_PRECISION,
)


class TaskBuffer(NamedTuple):
    """One compiled input identified by path, with its live module binding."""

    path: str
    owner: torch.nn.Module
    name: str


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


def compile_graph(
    model: torch.nn.Module,
    fparam: torch.Tensor | None,
    aparam: torch.Tensor | None,
    charge_spin: torch.Tensor | None,
    spin: torch.Tensor | None,
    compile_opts: dict[str, Any] | None = None,
    task_buffers: tuple[TaskBuffer, ...] = (),
    num_probes: int = 0,
    compute_hessian: bool = False,
    do_atomic_virial: bool = False,
    force_only: bool = False,
    mesh_regime: str | None = None,
) -> torch.nn.Module:
    """Trace and compile a graph lower with dynamic frame, node and edge axes.

    The GRAPH analogue of :func:`compile_nlist`.  Builds a small synthetic
    NeighborGraph with prime-controlled ``nf`` / ``N`` / ``E`` axes (so make_fx's
    duck-shape unification keeps the three dynamic dims as distinct symbols),
    traces ``model.forward_common_lower_graph`` with ``edge_vec`` as the autograd
    leaf, and translates the internal fitting keys to the public energy-model
    keys (``atom_energy`` / ``energy`` / ``force`` / ``virial``).  The compiled
    callable accepts the positional graph tensors plus the promoted task buffers
    and returns those public keys on the FLAT node axis (``N == sum(n_node)``);
    the caller restores them to ``(nf, nloc, *)``.

    Native-spin models additionally carry the per-node moment as a second
    autograd leaf. Their compiled lower returns ``force_mag`` and ``mask_mag``
    through the same model-owned translation used by eager execution.

    A model declaring topologies (``atomic_model.required_topologies()``)
    receives the fields of each, laid out by :func:`flatten_topologies`, as
    further inputs ahead of the task buffers; their dynamic axes, the pairs,
    the wave numbers or the axes of the mesh, are symbols distinct from the
    other three.

    Parameters
    ----------
    model
        The (uncompiled) graph-eligible energy model.
    fparam, aparam, charge_spin, spin
        Representative optional inputs (or ``None``) so the traced branch
        matches the inputs supplied at run time.
        ``spin`` is the flat ``(N, 3)`` per-node moment.
    compile_opts
        User-supplied inductor options (merged over the built-in defaults).
    task_buffers
        Per-task buffers promoted to FX placeholders.
    num_probes
        Number of projected second derivatives to trace.
    compute_hessian
        Whether to vectorize the traced pullback over the Cartesian basis.
    do_atomic_virial
        Whether the lower also returns the per-atom virial.
    force_only
        Displaced evaluations need only forces and their parameter pullbacks.
    mesh_regime
        PME mesh regime (``"contact"``, ``"full_fft"``, ``"spectral"``, or
        ``None``) selecting the synthetic mesh sample.
    """
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    task_buf_vals_trace = task_buffer_values(task_buffers)
    # Symbolic tracing merges equal sample sizes. Choose independent
    # dimensions for frame reductions, node features and edge scatters.
    forbidden = forbidden_dims_from_model(model, task_buf_vals_trace)
    if num_probes:
        forbidden.add(num_probes)
    if charge_spin is not None and charge_spin.shape[-1] > 1:
        forbidden.add(int(charge_spin.shape[-1]))

    trace_nf = next_safe_prime(5, forbidden)
    # nloc such that N = trace_nf * nloc is collision-free (and != trace_nf).
    trace_nloc = 7
    while (trace_nf * trace_nloc) in (forbidden | {trace_nf}):
        trace_nloc += 1
    trace_nodes = trace_nf * trace_nloc

    from deepmd.pt_expt.utils.serialization import (
        build_synthetic_graph_inputs,
        build_synthetic_topologies,
        check_graph_trace_torch_version,
        check_mesh_compile_torch_version,
        count_synthetic_graph_edges,
    )

    check_graph_trace_torch_version(model)

    # The full graph may exceed a descriptor's selection width. The
    # sample uses its actual edge count plus at least two guard edges.
    # FX keeps the real model parameters on their original device.
    trace_device = next(model.parameters()).device
    check_mesh_compile_torch_version(model, trace_device)
    e_real = count_synthetic_graph_edges(
        model,
        nframes=trace_nf,
        nloc=trace_nloc,
        dtype=GLOBAL_PT_FLOAT_PRECISION,
        device=trace_device,
    )
    e_max = next_safe_prime(e_real + 2, forbidden | {trace_nf, trace_nodes})
    sample = build_synthetic_graph_inputs(
        model,
        e_max=e_max,
        nframes=trace_nf,
        nloc=trace_nloc,
        dtype=GLOBAL_PT_FLOAT_PRECISION,
        device=trace_device,
        want_fparam=fparam is not None,
        want_aparam=aparam is not None,
        want_charge_spin=charge_spin is not None,
        want_spin=spin is not None,
        canonicalize=False,
    )
    # The synthetic export schema places spin before the three frame
    # conditions. GraphInputs places it last.
    if spin is not None:
        sample = (*sample[:-4], *sample[-3:], sample[-4])
    else:
        sample = (*sample, None)
    inputs = GraphInputs(*sample)
    # The dynamic axes of the topologies take sample lengths distinct from the
    # other three and from the CSR offsets.
    s_topologies = build_synthetic_topologies(
        model,
        trace_nodes,
        next_safe_prime(
            e_max + 2, forbidden | {trace_nf, trace_nodes, trace_nodes + 1, e_max}
        ),
        dtype=GLOBAL_PT_FLOAT_PRECISION,
        device=trace_device,
        nframes=trace_nf,
        forbidden=forbidden | {e_max},
        mesh_regime=mesh_regime,
    )
    topology_names = tuple(s_topologies)
    s_topology_vals = flatten_topologies(s_topologies)
    n_topology_vals = len(s_topology_vals)
    probe_count = 1 if compute_hessian else num_probes
    sample_directions = (
        (inputs.edge_vec.new_ones((trace_nodes, 3, probe_count)),)
        if probe_count
        else ()
    )

    def fn(
        *values: torch.Tensor | None,
    ) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], torch.Tensor]:
        graph = GraphInputs(*values[: len(inputs)])
        extra = values[len(inputs) :]
        topologies = unflatten_topologies(topology_names, extra[:n_topology_vals])
        probes = extra[n_topology_vals] if probe_count else None
        task_buf_vals = extra[n_topology_vals + len(sample_directions) :]
        with _trace_task_buffers(task_buffers, task_buf_vals):
            result = graph.evaluate(
                model,
                topologies,
                probes,
                force_only=force_only,
                do_atomic_virial=do_atomic_virial,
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
    )(*inputs, *s_topology_vals, *sample_directions, *task_buf_vals_trace)

    # The per-frame virial reduction scatters E edges into the (nf, 3, 3) virial
    # via an atomic_add; inductor's CPU vectorizer asserts on that scatter's
    # scalar index (``index.is_vec``).  Disable CPU SIMD for the graph lower so
    # the scatter is emitted scalar — numerically this only removes a
    # reduction-order source, keeping eager==compiled within fp64 tolerance.
    return compile_lower(
        traced_lower,
        compile_opts,
        extra_options={"cpp.simdlen": 0},
        direction_arg=len(inputs) + n_topology_vals if compute_hessian else None,
    )
