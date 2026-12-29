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

import torch

from deepmd.dpmodel.neighbor.graph import (
    PME_MESH,
    unflatten_topologies,
)
from deepmd.pt_expt.execution.compat import (
    traced_output_keys,
)
from deepmd.pt_expt.export.aoti import (
    symbolic_shapes,
)
from deepmd.pt_expt.export.archive import (
    place_program,
)
from deepmd.pt_expt.export.graph import (
    trace_graph,
)
from deepmd.pt_expt.export.inputs import (
    TraceInputs,
    trace_inputs,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.export.snapshot import (
        PreparedModel,
    )

log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class TracedLower:
    """A lower with its deployment metadata and ordered user input names."""

    program: torch.export.ExportedProgram
    metadata: dict[str, Any]
    input_names: tuple[str, ...]


def _relax_shape_guards(graph_module: torch.nn.Module) -> None:
    """Keep valid empty neighborhoods and image-free spin frames in the domain.

    Builders supply guarded edge slots and valid spin pairs. Deferred
    _assert_scalar guards can specialize these dynamic axes to the trace
    sample. A constant condition preserves the FX structure needed by
    the traced derivatives, including those in nested mesh branches.
    """
    graph = graph_module.graph
    for node in list(graph.nodes):
        if (
            node.op == "call_function"
            and node.target is torch.ops.aten._assert_scalar.default
        ):
            node.args = (True, node.args[1])
    graph_module.recompile()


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


def _trace_model(
    prepared: PreparedModel, inputs: TraceInputs, *, with_comm: bool
) -> tuple[torch.nn.Module, list[str]]:
    """Lower coordinate derivatives once per required reciprocal-space regime."""
    snapshot = prepared.snapshot
    model = snapshot.model
    atomic = prepared.metadata["do_atomic_virial"]
    if snapshot.graph and snapshot.route is None:
        traced = trace_graph(model, inputs, do_atomic_virial=atomic)
    else:
        kwargs = inputs.named()
        if snapshot.route is not None:
            trace = model.forward_lower_canonical_graph_exportable
            kwargs["_route"] = snapshot.route
        elif with_comm:
            trace = model.forward_common_lower_exportable_with_comm
        else:
            trace = model.forward_common_lower_exportable
        traced = trace(
            **kwargs,
            do_atomic_virial=atomic,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )
    keys = traced_output_keys(traced)
    if PME_MESH not in inputs.topology_names:
        return traced, keys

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
    if keys != traced_output_keys(contact):
        raise RuntimeError("The two PME regimes must return the same outputs.")
    return _MeshLower(traced, contact, inputs), keys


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
        unit.set_export_checkpointing(checkpointed)

    inputs = trace_inputs(prepared, with_comm=with_comm)
    label = "multi-rank inference graph" if with_comm else "inference graph"
    with symbolic_shapes():
        log.info("Tracing the %s...", label)
        log.debug("Tracing the lower graph on CPU (make_fx).")
        traced, metadata["output_keys"] = _trace_model(
            prepared, inputs, with_comm=with_comm
        )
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

    if not metadata["bounded_neighbors"] or metadata["is_spin"]:
        for module in program.graph_module.modules():
            if isinstance(module, torch.fx.GraphModule):
                _relax_shape_guards(module)

    # The signature includes the None constants omitted by the AOTI runtime.
    # Bind by position even when a nested FX graph generates argument names.
    signature = dict(
        zip(inputs.fields, program.graph_signature.user_inputs, strict=True)
    )
    host = {signature[name] for name, field in inputs.fields.items() if field.host}
    if snapshot.graph:
        source = {signature["source_order"], signature["source_row_ptr"]}
        metadata["graph_source_csr"] = any(
            node.users
            for node in program.graph.nodes
            if node.op == "placeholder" and node.name in source
        )
        if metadata["graph_main_halo"] != ("halo_send" in signature):
            raise ValueError("Graph program and metadata disagree on halo inputs")
        if snapshot.route is not None and metadata["canonical_has_long_range"] != (
            "coord" in signature
        ):
            raise ValueError("Canonical program and metadata disagree on field inputs")

    if prepared.charge_state is not None:
        metadata["charge_state_constants"] = prepared.charge_state.constants(program)
    if host and not snapshot.aoti:
        metadata["host_inputs"] = sorted(host)
    if snapshot.target_device.type != "cpu":
        program = place_program(program, snapshot.target_device, host)
    return TracedLower(program, metadata, tuple(signature))
