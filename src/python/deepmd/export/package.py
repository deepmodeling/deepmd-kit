# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compile the lower and its auxiliary programs into one deployment archive."""

from __future__ import (
    annotations,
)

import logging
import re
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.execution.programs.archive import (
    CHARGE_STATE_PROGRAM,
    CHECKPOINT_PROGRAM,
    COMM_PROGRAM,
    symbolic_shapes,
)
from deepmd.execution.programs.layout import (
    check_layout,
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

    from deepmd.execution.programs.aoti import (
        load_package,
    )

    inputs = lower.program.example_inputs[0]
    values = dict(zip(lower.input_names, inputs, strict=True))
    device = values["atype"].device
    runner = load_package(
        str(path),
        device,
        lower.metadata["program_layout"],
        tuple(lower.metadata["output_keys"]),
    )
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


def _signature(lower: TracedLower, *, single_frame: bool = False) -> tuple:
    """Compare related axes across a program independently of FX symbol names.

    The communication variant has its own inputs and fixes the frame count
    to one. Both variants use the same node axis for physical outputs.
    Recomputation also reuses the original input storage and strides.
    """
    layout = lower.metadata["program_layout"]
    symbols: dict[str, str] = {}

    def axis(n: int | str) -> str:
        return re.sub(
            r"\b[su]\d+\b",
            lambda m: symbols.setdefault(m[0], f"dim{len(symbols)}"),
            str(n),
        )

    def tensor(slot: dict[str, Any] | None, *, strides: bool) -> tuple | None:
        if slot is None:
            return None
        shape = tuple(map(axis, slot["shape"]))
        stride = tuple(map(axis, slot["stride"])) if strides else ()
        return slot["device"], slot["dtype"], shape, stride

    inputs = []
    for field in layout["inputs"]:
        name, slot = field["name"], field["tensor"]
        if single_frame:
            if name not in ("atype", "n_node"):
                continue
            if name == "n_node":
                symbols[str(slot["shape"][0])] = "1"
        inputs.append((name, tensor(slot, strides=not single_frame)))
    outputs = [
        (name, tensor(slot, strides=False))
        for name, slot in zip(
            lower.metadata["output_keys"], layout["outputs"], strict=True
        )
    ]
    return inputs, outputs


def _compile_checkpoint(
    destination: Path,
    prepared: PreparedModel,
    lower: TracedLower,
    options: dict[str, Any],
) -> Path | None:
    """Package activation recomputation only when it reduces the workspace."""
    checkpoint = trace_lower(prepared, checkpointed=True)
    if _signature(checkpoint) != _signature(lower) or _halo_schedule(
        checkpoint.program
    ) != _halo_schedule(lower.program):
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
    checkpoint_node, checkpoint_edge = _canonical_workspace(path, checkpoint)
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


def generate_programs(
    destination: Path, prepared: PreparedModel
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Write the selected program and return its layout and staged companions.

    A native operator can be part of a larger tensor computation. The generated
    program also owns any remaining readout, halo and output transformations.
    """
    snapshot = prepared.snapshot
    lower = trace_lower(prepared)
    if not snapshot.package:
        torch.export.save(lower.program, destination)
        return lower.metadata, {}

    from deepmd.execution.programs.compat import (
        aoti_graph_layout_guards,
    )

    metadata, profile = lower.metadata, prepared.cuda_profile
    if profile is not None:
        # The descriptor profile precedes program-specific compiler choices.
        metadata["freeze_profile"] = (
            profile.sample_atoms,
            profile.realize_opcount_threshold,
        )
        metadata["autotune_gemm"] = profile.autotune_gemm

    options = compiler_options(prepared)
    primary = lower_options(prepared, options)
    log.debug("Primary AOTInductor options: %s", primary)
    log.info(
        "Compiling the model for %s. This may take several minutes.",
        snapshot.target_device,
    )
    programs: dict[str, Path] = {}
    device = metadata["program_layout"]["device"]
    with aoti_graph_layout_guards(), symbolic_shapes():
        compile_lower_package(lower.program, str(destination), primary, device=device)
        if len(prepared.checkpoint_units) > 1 and prepared.charge_state is None:
            checkpoint = _compile_checkpoint(destination, prepared, lower, primary)
            if checkpoint is not None:
                programs[CHECKPOINT_PROGRAM] = checkpoint

        if metadata["has_comm_artifact"]:
            comm = trace_lower(prepared, with_comm=True)
            if _signature(comm, single_frame=True) != _signature(
                lower, single_frame=True
            ):
                raise RuntimeError(
                    "The distributed lower changed the model output schema."
                )
            metadata["comm_layout"] = comm.metadata["program_layout"]
            log.info(
                "Compiling the MPI program for %s. This may take several more minutes.",
                snapshot.target_device,
            )
            path = destination.with_name(COMM_PROGRAM)
            compile_lower_package(comm.program, str(path), primary, device=device)
            programs[COMM_PROGRAM] = path

    if prepared.charge_state is not None:
        log.info("Preparing charge-state updates for inference...")
        state = prepared.charge_state.export(snapshot.target_device)
        metadata["charge_state_layout"] = program_layout(state, ("charge_spin",))
        check_layout(metadata, "charge_state_layout", str(destination))
        path = destination.with_name(CHARGE_STATE_PROGRAM)
        compile_lower_package(state, str(path), options, device=device)
        programs[CHARGE_STATE_PROGRAM] = path
    return metadata, programs
