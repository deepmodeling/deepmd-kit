# SPDX-License-Identifier: LGPL-3.0-or-later
"""Trace tensor components on graph samples with independent dynamic axes."""

import io
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.neighbor.graph import (
    GraphLayout,
    build_neighbor_graph,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
)
from deepmd.execution.programs.samples import (
    sample_geometry,
)
from deepmd.execution.runtime.communication import (
    BorderPlan,
)


def graph_example(
    model: torch.nn.Module,
    *,
    nframes: int,
    nloc: int,
    dtype: torch.dtype,
    device: torch.device,
    capacity: int | None = None,
    spin: torch.Tensor | None = None,
) -> GraphInputs:
    """Reserve the final node in each multi-atom frame as a halo row."""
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

    return GraphInputs.from_graph(
        graph,
        atype.reshape(-1),
        n_local=(graph.n_node - 1).clamp(min=1),
        fparam=zeros(nframes, model.get_dim_fparam()),
        aparam=zeros(atype.numel(), model.get_dim_aparam()),
        charge_spin=zeros(nframes, model.get_dim_chg_spin()),
        spin=spin,
    )


def graph_shapes(
    inputs: GraphInputs, *, max_seq_len: int | None = None
) -> tuple[dict[int, Any] | None, ...]:
    """Link the dynamic node, edge and frame axes of a local graph."""
    maximum = torch.iinfo(torch.int64).max
    frames = torch.export.Dim("frames", min=1, max=maximum // 9)
    nodes = torch.export.Dim("nodes", min=1, max=maximum // 3)
    edges = torch.export.Dim("edges", min=0, max=maximum // 3)
    if inputs.graph.coord is not None and inputs.graph.selection is None:
        edges = 0
    axes = {
        "coord": {0: nodes},
        "atype": {0: nodes},
        "n_node": {0: frames},
        "n_local": {0: frames},
        "edge_index": {1: edges},
        "edge_vec": {0: edges},
        "edge_mask": {0: edges},
        "destination_order": {0: torch.export.Dim("destination_order", min=0)},
        "destination_row_ptr": {0: nodes + 1},
        "source_order": {0: torch.export.Dim("source_order", min=0)},
        "source_row_ptr": {0: nodes + 1},
        "fparam": {0: frames},
        "aparam": {0: nodes},
        "charge_spin": {0: frames},
        "spin": {0: nodes},
        "centers": {0: nodes},
        "displacements": {0: edges},
        "sources": {0: edges},
    }
    if max_seq_len is not None:
        axes["token_mask"] = {
            0: frames,
            1: torch.export.Dim("tokens", min=4, max=max_seq_len + 2),
        }
    return tuple(
        axes[name] if value is not None else None
        for name, value in inputs.named_tensors(magnetic=inputs.spin is not None)
    )


def trace_graph(
    model: torch.nn.Module,
    inputs: GraphInputs,
    *,
    do_atomic_virial: bool = False,
    border: BorderPlan | None = None,
) -> torch.fx.GraphModule:
    """Trace a graph calculation with optional forward and reverse halo exchange."""
    magnetic = inputs.spin is not None
    selection = inputs.graph.selection
    args = inputs.tensor_args(magnetic=magnetic)
    if border is not None:
        args += (border.send_nodes, border.swaps, border.communicator)

    def evaluate(*values: torch.Tensor | None) -> dict[str, torch.Tensor]:
        exchange = None
        if border is not None:
            exchange = BorderPlan(*values[-3:])
            values = values[:-3]
        batch = GraphInputs.from_tensor_args(
            values,
            magnetic=magnetic,
            molecular=inputs.graph.coord is not None,
            limit=selection.limit if selection is not None else None,
            preserve_holes=selection is not None and selection.preserve_holes,
            destination_sorted=inputs.graph.destination_sorted,
        )
        return batch.evaluate(
            model,
            {},
            do_atomic_virial=do_atomic_virial,
            comm_dict=exchange,
            input_precision=batch.external_precision,
        )

    return make_fx(evaluate, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
        *args
    )


def export_save_load_and_compare(
    fn: Callable[..., Any],
    inputs: tuple,
    eager_outputs: torch.Tensor | tuple,
    dynamic_shapes: tuple,
    rtol: float = 0.0,
    atol: float = 1e-12,
    *,
    extra_inputs: tuple,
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
    extra_inputs : tuple
        A second batch with different dynamic dimensions.

    Returns
    -------
    loaded_module : torch.nn.Module
        The reloaded component for further checks with different input shapes.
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
    with io.BytesIO() as stream:
        torch.export.save(exported, stream)
        stream.seek(0)
        loaded = torch.export.load(stream).module()

    torch.testing.assert_close(loaded(*inputs), eager_outputs, rtol=rtol, atol=atol)
    torch.testing.assert_close(
        loaded(*extra_inputs), fn(*extra_inputs), rtol=rtol, atol=atol
    )
    return loaded
