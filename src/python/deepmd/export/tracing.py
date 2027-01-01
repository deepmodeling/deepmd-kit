# SPDX-License-Identifier: LGPL-3.0-or-later
"""Trace geometry derivatives and export an executable lower on its target."""

from __future__ import (
    annotations,
)

import dataclasses
import logging
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.neighbor.graph import (
    PME_MESH,
    unflatten_topologies,
)
from deepmd.execution.programs.archive import (
    place_program,
    symbolic_shapes,
)
from deepmd.execution.programs.layout import (
    HOST_INPUTS,
    check_layout,
)
from deepmd.execution.runtime import (
    torch,
)
from deepmd.execution.runtime.precision import (
    amp_device_error,
)
from deepmd.export.graph import (
    trace_graph,
)
from deepmd.export.inputs import (
    TraceInputs,
    trace_inputs,
)

if TYPE_CHECKING:
    from deepmd.export.snapshot import (
        PreparedModel,
    )

log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class TracedLower:
    """A lower with its deployment metadata and ordered user input names."""

    program: torch.export.ExportedProgram
    metadata: dict[str, Any]

    @property
    def input_names(self) -> tuple[str, ...]:
        """Return the input order including the optional slots of the graph ABI."""
        inputs = self.metadata["program_layout"]["inputs"]
        return tuple(field["name"] for field in inputs)


def program_layout(
    program: torch.export.ExportedProgram, input_names: tuple[str, ...]
) -> dict[str, Any]:
    """Describe the exported tensor slots without specializing symbolic sizes.

    An expression shared between shapes and strides denotes the same dynamic
    extent throughout this program. Output slots follow the flat order of
    the public output keys or, for a rebuild program, the lifted constants.
    """
    signature = program.graph_signature
    visible = set(signature.user_inputs) | set(signature.user_outputs)
    tensors = {
        node.name: node.meta["val"]
        for node in program.graph.nodes
        if node.name in visible
    }

    def dimensions(values: tuple[int, ...]) -> list[int | str]:
        return [str(n) if isinstance(n, torch.SymInt) else n for n in values]

    def slot(name: str | None) -> dict[str, Any] | None:
        if name is None:
            return None
        tensor = tensors[name]
        return {
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "device": tensor.device.type,
            "shape": dimensions(tensor.shape),
            "stride": dimensions(tensor.stride()),
        }

    inputs = [
        {"name": name, "tensor": slot(node)}
        for name, node in zip(input_names, signature.user_inputs, strict=True)
    ]
    # Graphs start with atom types and rebuild programs with a charge state.
    # Both are device inputs, even for a graph with host exchange controls.
    return {
        "device": inputs[0]["tensor"]["device"],
        "inputs": inputs,
        "outputs": [slot(node) for node in signature.user_outputs],
    }


class _MeshLower(torch.nn.Module):
    """Select the spectral or self-only graph from the dynamic mesh axes.

    Both graphs consume the same input layout. The frame mask distinguishes
    isolated systems from periodic cells on a minimal mesh. The branch uses
    only shape metadata, so its selection reads no device values.
    """

    def __init__(
        self,
        full: torch.nn.Module,
        contact: torch.nn.Module,
        inputs: TraceInputs,
    ) -> None:
        super().__init__()
        self.full = full
        self.contact = contact
        self.names = inputs.topology_names
        self.start = inputs.topology_slice.start
        self.end = inputs.topology_slice.stop

    def forward(self, *args: Any) -> dict[str, torch.Tensor]:
        fields = unflatten_topologies(self.names, args[self.start : self.end])
        return torch.cond(
            fields[PME_MESH].has_spectral_modes(),
            lambda: self.full(*args),
            lambda: self.contact(*args),
            (),
        )


def _trace_model(prepared: PreparedModel, inputs: TraceInputs) -> torch.nn.Module:
    """Lower coordinate derivatives once per required reciprocal-space regime."""
    snapshot = prepared.snapshot
    model = snapshot.model
    atomic = prepared.metadata["do_atomic_virial"]
    if snapshot.route is None:
        traced = trace_graph(model, inputs, do_atomic_virial=atomic)
    else:
        traced = model.trace_canonical_graph(
            inputs.named(),
            route=snapshot.route,
            do_atomic_virial=atomic,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )
    if PME_MESH not in inputs.topology_names:
        return traced

    # At two points per axis the mesh has only the self interaction. Trace
    # this shape with exactly the same ABI and weights as the spectral path.
    fields = inputs.fields.copy()
    for axis in range(1, 4):
        name = f"{PME_MESH}_mode_{axis}"
        field = fields[name]
        fields[name] = dataclasses.replace(field, value=field.value[:2])
    contact = trace_graph(
        model, dataclasses.replace(inputs, fields=fields), do_atomic_virial=atomic
    )
    # torch.cond checks the complete pytree of both branches during export.
    return _MeshLower(traced, contact, inputs)


def _amp_trace_device(
    model: torch.nn.Module, target: torch.device
) -> torch.device | None:
    """Select live CUDA tracing when descriptor BF16 autocast must be baked in."""
    if target.type != "cuda":
        return None
    active = any(
        getattr(module, "use_amp_infer", False)
        and getattr(module, "compute_precision", getattr(module, "precision", None))
        != "float64"
        and not getattr(module, "compress", False)
        and not (
            hasattr(module, "build_edge_features")
            and getattr(module, "spin", None) is not None
        )
        for module in model.modules()
    )
    if not active:
        return None
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Exporting a CUDA program with DP_AMP_INFER=1 requires an "
            "available CUDA device."
        )
    if (error := amp_device_error(torch.bfloat16, target)) is not None:
        raise RuntimeError(error)
    return target


def _move_trace_inputs(inputs: TraceInputs, device: torch.device) -> TraceInputs:
    """Move non-host trace sample tensors to ``device`` while keeping host controls on CPU."""
    fields = {
        name: field
        if (name in HOST_INPUTS or field.value is None)
        else dataclasses.replace(field, value=field.value.to(device))
        for name, field in inputs.fields.items()
    }
    return dataclasses.replace(inputs, fields=fields)


def trace_lower(
    prepared: PreparedModel, *, with_comm: bool = False, checkpointed: bool = False
) -> TracedLower:
    """Trace and export a lower using the tensor layout of its deployment ABI."""
    snapshot = prepared.snapshot
    metadata = prepared.metadata.copy()
    if with_comm and not metadata["has_comm_artifact"]:
        raise ValueError(
            f"with_comm=True is unsupported for lower_kind={snapshot.lower_kind!r}: "
            "this deployment does not use a separate with-comm artifact."
        )
    for unit in prepared.checkpoint_units:
        unit.set_activation_checkpointing(checkpointed)

    inputs = trace_inputs(prepared, with_comm=with_comm)
    trace_target = _amp_trace_device(snapshot.model, snapshot.target_device)
    label = "multi-rank inference graph" if with_comm else "inference graph"
    if trace_target is not None:
        # ExportedProgram references live parameter and buffer tensors of the
        # private snapshot model, so keep them on the target device after export.
        snapshot.model.to(trace_target)
        inputs = _move_trace_inputs(inputs, trace_target)
    with symbolic_shapes():
        log.info("Tracing the %s...", label)
        log.debug(
            "Tracing the lower graph on %s (make_fx).",
            trace_target if trace_target is not None else "CPU",
        )
        traced = _trace_model(prepared, inputs)
        log.info("Exporting the %s...", label)
        log.debug("Exporting the traced graph (torch.export).")
        shapes = inputs.dynamic_shapes
        # A variadic conditional module binds the entire argument list as
        # one tuple. Ordinary FX modules declare one formal per ABI slot.
        if isinstance(traced, _MeshLower):
            shapes = (shapes,)
        program = torch.export.export(
            traced,
            inputs.args,
            dynamic_shapes=shapes,
            strict=False,
            prefer_deferred_runtime_asserts_over_guards=True,
        )

    # The signature includes the None constants omitted by the AOTI runtime.
    # Bind by position even when a nested FX graph generates argument names.
    signature = dict(
        zip(inputs.fields, program.graph_signature.user_inputs, strict=True)
    )
    # The exported call specification binds the flat native result to its
    # public names without executing accelerator operators on the tracing host.
    outputs = program.call_spec.out_spec.unflatten(program.graph_signature.user_outputs)
    if not isinstance(outputs, dict) or not all(isinstance(k, str) for k in outputs):
        raise TypeError("The exported model must return a dictionary with string keys")
    metadata["output_keys"] = list(outputs)
    host = {node for name, node in signature.items() if name in HOST_INPUTS}
    source = {signature["source_order"], signature["source_row_ptr"]}
    metadata["graph_source_csr"] = any(
        node.users
        for node in program.graph.nodes
        if node.op == "placeholder" and node.name in source
    )
    if prepared.charge_state is not None:
        metadata["charge_state_constants"] = prepared.charge_state.constants(program)
    if host and not snapshot.package:
        metadata["host_inputs"] = sorted(host)
    if snapshot.target_device.type != "cpu" and trace_target is None:
        program = place_program(program, snapshot.target_device, host)
    metadata["program_layout"] = program_layout(program, tuple(signature))
    check_layout(metadata, "program_layout", label, exchange=with_comm)
    return TracedLower(program, metadata)
