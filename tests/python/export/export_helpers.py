# SPDX-License-Identifier: LGPL-3.0-or-later
"""Helpers for enhanced per-module export tests.

Provides symbolic tracing, torch.export with dynamic shapes, and .pte
save/load round-trip verification used by descriptor, fitting, and model
tests.
"""

from __future__ import (
    annotations,
)

import tempfile
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.execution.graph import (
        GraphInputs,
    )
    from deepmd.export.inputs import (
        TraceInputs,
    )
    from deepmd.export.tracing import (
        TracedLower,
    )


def trace_model(
    data: dict,
    *,
    lower_kind: str = "auto",
    do_atomic_virial: bool = False,
    with_comm: bool = False,
    aoti: bool = False,
    device: torch.device | None = None,
) -> TracedLower:
    """Trace a model through the exporter's model preparation without compiling a package."""
    from deepmd.export.snapshot import (
        prepare_model,
        resolve_export,
    )
    from deepmd.export.tracing import (
        trace_lower,
    )

    path = "model.pt2" if aoti or with_comm else "model.pte"
    snapshot = resolve_export(path, data, lower_kind, device=device)
    with snapshot.kernel_policy():
        prepared = prepare_model(
            snapshot, do_atomic_virial=do_atomic_virial, with_comm=with_comm
        )
        return trace_lower(prepared, with_comm=with_comm)


def graph_example(
    model: torch.nn.Module,
    *,
    nframes: int,
    nloc: int,
    dtype: torch.dtype,
    device: torch.device,
    capacity: int | None = None,
    canonical: bool = False,
    spin: torch.Tensor | None = None,
) -> TraceInputs:
    """Supply a fixed runtime shape distinct from the symbolic export sample."""
    from deepmd.dpmodel.neighbor.graph import (
        GraphLayout,
        build_neighbor_graph,
    )
    from deepmd.execution.graph import (
        GraphInputs,
    )
    from deepmd.execution.programs.samples import (
        sample_geometry,
    )
    from deepmd.export.inputs import (
        graph_inputs,
    )

    coord, atype, cell = sample_geometry(
        model, nframes=nframes, nloc=nloc, dtype=dtype, device=device
    )
    graph = build_neighbor_graph(
        coord,
        atype,
        cell,
        model.get_rcut(),
        layout=GraphLayout(edge_capacity=capacity),
        canonicalize=True,
    )

    def zeros(n: int, width: int) -> torch.Tensor | None:
        return coord.new_zeros((n, width)) if width else None

    inputs = GraphInputs.from_graph(
        graph,
        atype.reshape(-1),
        n_local=(graph.n_node - 1).clamp(min=1),
        fparam=zeros(nframes, model.get_dim_fparam()),
        aparam=zeros(atype.numel(), model.get_dim_aparam()),
        charge_spin=zeros(nframes, model.get_dim_chg_spin()),
        spin=spin,
    )
    return graph_inputs(inputs, canonical=canonical)


def graph_from_sample(sample: TraceInputs) -> GraphInputs:
    """Bind the atom, edge and condition tensors of an ordinary graph sample."""
    from deepmd.execution.graph import (
        GraphInputs,
    )

    return GraphInputs.from_tensor_args(
        sample.args,
        magnetic="spin" in sample.fields,
        destination_sorted=True,
        limit=sample.selection_limit,
        preserve_holes=sample.preserve_holes,
        molecular="coord" in sample.fields,
    )


def export_save_load_and_compare(
    fn: Callable[..., Any],
    inputs: tuple,
    eager_outputs: torch.Tensor | tuple,
    dynamic_shapes: tuple,
    rtol: float = 0.0,
    atol: float = 1e-12,
    *,
    extra_inputs: tuple | None = None,
) -> torch.nn.Module:
    """Compare eager execution with the symbolic trace and the reloaded program.

    Parameters
    ----------
    fn : callable
        The function to trace (same one used for eager and concrete make_fx).
    inputs : tuple of torch.Tensor
        Input tensors for the function.
    eager_outputs : torch.Tensor or tuple of torch.Tensor
        Reference outputs from eager execution.
    dynamic_shapes : tuple
        Dynamic shape specs for torch.export.export.
    rtol, atol : float
        Tolerances for torch.testing.assert_close.
    extra_inputs : tuple, optional
        Additional dynamic inputs. Rectangular fitting batches default to
        their first frame. Graphs require a separately constructed batch.

    Returns
    -------
    loaded_module : torch.nn.Module
        The module loaded from the .pte round-trip, for further testing.
    """
    traced = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(*inputs)
    torch.testing.assert_close(traced(*inputs), eager_outputs, rtol=rtol, atol=atol)
    exported = torch.export.export(
        traced,
        inputs,
        dynamic_shapes=dynamic_shapes,
        strict=False,
        prefer_deferred_runtime_asserts_over_guards=True,
    )
    with tempfile.NamedTemporaryFile(suffix=".pte") as f:
        torch.export.save(exported, f.name)
        loaded = torch.export.load(f.name).module()

    torch.testing.assert_close(loaded(*inputs), eager_outputs, rtol=rtol, atol=atol)
    if extra_inputs is None:
        extra_inputs = tuple(t[:1] if t is not None else None for t in inputs)
    torch.testing.assert_close(
        loaded(*extra_inputs), fn(*extra_inputs), rtol=rtol, atol=atol
    )
    return loaded


def check_graph_program(
    model: torch.nn.Module,
    program: torch.nn.Module,
    metadata: dict,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
    *,
    spin: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
) -> TraceInputs:
    """Replay a complete physical batch and compare every public model output."""
    from deepmd.execution.geometry.batch import (
        build_batch_graph,
    )
    from deepmd.execution.graph import (
        GraphInputs,
    )
    from deepmd.export.inputs import (
        graph_inputs,
    )

    batch = build_batch_graph(
        model,
        "dense",
        coord,
        atype,
        box,
        None,
        spin=spin,
        with_csr=not metadata["bounded_neighbors"],
    )
    bound = GraphInputs.from_batch(
        model,
        batch,
        coord,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        spin=spin,
    )
    # Complete frames own every site. The owner map uses physical atom rows,
    # even when the exported site graph contains a virtual partner per atom.
    owners = None
    if metadata["graph_reads_owner"]:
        owners = torch.arange(atype.numel(), device=atype.device)
    bound.graph.n_local = bound.graph.n_node
    inputs = graph_inputs(bound, owner_index=owners)
    actual = batch.restore(
        dict(program(*inputs.args)), model.translated_output_def(), atype.shape[1]
    )
    moments = () if spin is None else (spin,)
    expected = model(
        coord,
        atype,
        *moments,
        box=box,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        do_atomic_virial=metadata["do_atomic_virial"],
    )
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    return inputs


def check_graph_export(
    model: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
    *,
    output_keys: tuple[str, ...],
    spin: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    do_atomic_virial: bool = False,
) -> tuple[torch.nn.Module, TraceInputs]:
    """Reload a dynamic graph program and return its verified runtime arguments."""
    from deepmd.execution.bindings.records import (
        serialize_model,
    )

    lower = trace_model(
        serialize_model(model, None),
        do_atomic_virial=do_atomic_virial,
        device=coord.device,
    )
    assert set(output_keys) <= set(lower.metadata["output_keys"])
    with tempfile.NamedTemporaryFile(suffix=".pte") as f:
        torch.export.save(lower.program, f.name)
        loaded = torch.export.load(f.name).module()

    inputs = check_graph_program(
        model,
        loaded,
        lower.metadata,
        coord,
        atype,
        box,
        spin=spin,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
    )
    return loaded, inputs


def make_fitting_dynamic_shapes(
    has_gr: bool = False,
    has_fparam: bool = False,
    has_aparam: bool = False,
) -> tuple:
    """Build dynamic shapes for fitting inputs (descriptor, atype[, gr][, fparam][, aparam]).

    Only nframes is marked dynamic. Fitting nets tested in isolation may
    specialize on nloc during symbolic tracing, making nloc incompatible
    with dynamic dim specs. In the full model pipeline, nloc comes from
    the descriptor output and remains dynamic; here we only test nframes.

    Parameters
    ----------
    has_gr : bool
        Whether the fitting takes a gr (rotation matrix) argument.
    has_fparam : bool
        Whether the fitting takes fparam.
    has_aparam : bool
        Whether the fitting takes aparam.
    """
    nframes_dim = torch.export.Dim("nframes", min=1)

    shapes: list = [
        {0: nframes_dim},  # descriptor: (nframes, nloc, dim_descrpt)
        {0: nframes_dim},  # atype: (nframes, nloc)
    ]
    if has_gr:
        shapes.append({0: nframes_dim})  # gr: (nframes, nloc, nnei, 3)
    if has_fparam:
        shapes.append({0: nframes_dim})  # fparam: (nframes, nfp)
    if has_aparam:
        shapes.append({0: nframes_dim})  # aparam: (nframes, nloc, nap)
    return tuple(shapes)
