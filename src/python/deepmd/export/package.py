# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compile the lower and its auxiliary programs into one deployment archive."""

from __future__ import (
    annotations,
)

import logging
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.execution.programs.archive import (
    symbolic_shapes,
)
from deepmd.export.aoti import (
    compile_lower_package,
    compiler_options,
    lower_options,
)
from deepmd.export.tracing import (
    program_layout,
    trace_lower,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    from deepmd.export.snapshot import (
        PreparedModel,
    )
    from deepmd.export.tracing import (
        TracedLower,
    )

log = logging.getLogger(__name__)


def _canonical_workspace(path: Path, lower: TracedLower) -> tuple[int, int]:
    """Estimate bytes per node and edge from the compiled CUDA schedule.

    Both samples keep the exporter's node set, conditioning and single-domain
    border plan. The sparse sample has just the two masked guard slots. The
    difference to the physical graph estimates the edge contribution. The
    peak includes outputs and operator scratch, but excludes caller-owned
    inputs and the constants of the warmed runner.
    """
    import math

    from torch._inductor import (
        aoti_load_package,
    )

    runner = aoti_load_package(str(path), run_single_threaded=True)
    inputs = lower.program.example_inputs[0]
    values = dict(zip(lower.input_names, inputs, strict=True))
    device = values["atype"].device
    source = values["source"]
    sparse = values.copy()
    for key in ("source", "edge_vec"):
        sparse[key] = torch.zeros_like(values[key][:2])
    for key in ("destination_row_ptr", "source_row_ptr"):
        sparse[key] = torch.zeros_like(values[key])
    sparse["source_order"] = torch.arange(
        2, dtype=values["source_order"].dtype, device=device
    )
    guards = tuple(sparse.values())

    def peak(sample: tuple[torch.Tensor, ...]) -> int:
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        runner(*sample)
        return torch.cuda.max_memory_allocated(device) - baseline

    runner(*guards)
    node_peak = peak(guards)
    edge_peak = peak(inputs) - node_peak
    # Include headroom for allocator rounding and shape-dependent workspace.
    return (
        math.ceil(1.1 * node_peak / values["atype"].shape[0]),
        math.ceil(1.1 * max(edge_peak, 0) / (source.shape[0] - 2)),
    )


def _halo_schedule(program: torch.export.ExportedProgram) -> list[str]:
    """Return the ordered forward and reverse halo calls of the joint trace."""
    exchanges = {
        "deepmd.border_exchange.default",
        "deepmd.border_exchange_backward.default",
    }
    return [
        str(node.target)
        for node in program.graph.nodes
        if node.op == "call_function" and str(node.target) in exchanges
    ]


def _compile_checkpoint(
    destination: Path,
    prepared: PreparedModel,
    lower: TracedLower,
    options: dict[str, Any],
) -> Path | None:
    """Package activation recomputation only when it reduces the workspace."""
    checkpoint = trace_lower(prepared, checkpointed=True)
    if (
        checkpoint.input_names != lower.input_names
        or checkpoint.program.graph_signature.user_inputs
        != lower.program.graph_signature.user_inputs
        or checkpoint.metadata["output_keys"] != lower.metadata["output_keys"]
        or _halo_schedule(checkpoint.program) != _halo_schedule(lower.program)
    ):
        raise RuntimeError(
            "activation recomputation changed the canonical inputs, outputs "
            "or halo exchange schedule"
        )

    # Keep lifetimes even for unused outputs of multi-output operators.
    # Inductor can then release those allocations immediately.
    directory = destination.parent / "checkpoint"
    directory.mkdir()
    path = directory / "model.pt2"
    compile_lower_package(
        checkpoint.program,
        str(path),
        {**options, "freezing": False, "use_dce": False},
        device=lower.metadata["program_layout"]["device"],
    )
    standard_node, standard_edge = _canonical_workspace(destination, lower)
    checkpoint_node, checkpoint_edge = _canonical_workspace(path, lower)
    if checkpoint_node >= standard_node and checkpoint_edge >= standard_edge:
        return None
    lower.metadata["checkpoint_layout"] = checkpoint.metadata["program_layout"]
    lower.metadata["canonical_checkpoint"] = {
        "standard_bytes_per_node": standard_node,
        "standard_bytes_per_edge": standard_edge,
        "checkpoint_bytes_per_node": checkpoint_node,
        "checkpoint_bytes_per_edge": checkpoint_edge,
    }
    return path


def compile_programs(
    destination: Path, prepared: PreparedModel, lower: TracedLower
) -> dict[str, Path]:
    """Compile into the staging directory and return the nested program files."""
    from deepmd.execution.programs.compat import (
        aoti_graph_layout_guards,
    )

    snapshot = prepared.snapshot
    metadata, profile = lower.metadata, prepared.cuda_profile
    if profile is not None:
        metadata["freeze_profile"] = (
            profile.sample_atoms,
            profile.realize_opcount_threshold,
        )
        metadata["autotune_gemm"] = profile.autotune_gemm

    options = compiler_options(prepared)
    primary = lower_options(
        prepared, options, charge_state=prepared.charge_state is not None
    )
    log.info(
        "Compiling and optimizing the model for efficient inference on %s. "
        "This typically takes several minutes.",
        snapshot.target_device,
    )
    programs: dict[str, Path] = {}
    device = metadata["program_layout"]["device"]
    with aoti_graph_layout_guards(), symbolic_shapes():
        compile_lower_package(lower.program, str(destination), primary, device=device)
        if len(prepared.checkpoint_units) > 1 and prepared.charge_state is None:
            checkpoint = _compile_checkpoint(destination, prepared, lower, primary)
            if checkpoint is not None:
                programs["forward_lower_checkpointed.pt2"] = checkpoint

        if metadata["has_comm_artifact"]:
            comm = trace_lower(prepared, with_comm=True)
            if comm.metadata["output_keys"] != metadata["output_keys"]:
                raise RuntimeError(
                    "The distributed lower changed the model output schema."
                )
            metadata["comm_layout"] = comm.metadata["program_layout"]
            log.info(
                "Compiling and optimizing the model for multi-rank inference on %s. "
                "This may take several more minutes.",
                snapshot.target_device,
            )
            path = destination.with_name("forward_lower_with_comm.pt2")
            compile_lower_package(comm.program, str(path), options, device=device)
            programs[path.name] = path

    if prepared.charge_state is not None:
        log.info("Preparing charge-state updates for inference...")
        state = prepared.charge_state.export(snapshot.target_device)
        metadata["charge_state_layout"] = program_layout(state, ("charge_spin",))
        path = destination.with_name("charge_state.pt2")
        compile_lower_package(state, str(path), options, device=device)
        programs[path.name] = path
    return programs
