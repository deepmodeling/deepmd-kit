# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select a model head and bind its prediction program to a device."""

from __future__ import (
    annotations,
)

import json
from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.checkpoint import (
    load_model_state,
    select_checkpoint_head,
)
from deepmd.config.branches import (
    CheckpointHead,
    resolve_checkpoint_head,
)
from deepmd.execution.kernels.dispatch import (
    backend_device,
    ensure_exported_kernels,
    kernel_target,
)
from deepmd.execution.programs.contract import (
    collect_common_graph_metadata,
    model_supports_embedding,
)
from deepmd.execution.runtime.device import (
    resolve_device,
)
from deepmd.execution.runtime.policy import (
    infer_compile_enabled,
)
from deepmd.export.archive import (
    bind_eager_state,
    deserialize_export_weights,
    load_pte,
    place_program,
    read_archive,
)
from deepmd.infer.graph.program import (
    BoxedGraph,
    LiveGraph,
    load_package,
)
from deepmd.infer.session.charge_state import (
    ChargeStateFold,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.output_def import (
        ModelOutputDef,
    )


@dataclass(frozen=True)
class ModelBinding:
    """A selected program and the records needed independently of its execution."""

    runner: LiveGraph | BoxedGraph | torch.nn.Module
    device: torch.device
    metadata: dict[str, Any]
    output_def: ModelOutputDef
    script: dict[str, Any]
    params: dict[str, Any]
    model_json: str | bytes = b""
    charge_state_fold: ChargeStateFold | None = None


def restore_weights(record: dict[str, Any]) -> tuple[torch.nn.Module, bool]:
    """Resolve feature support before applying the deployment neighborhood."""
    model = deserialize_export_weights(record)
    support = model_supports_embedding(model)
    if (
        support
        and record.get("auxiliary_tables")
        and "supports_embedding" not in record
    ):
        # Without a declared capability, both the stored tables and the
        # evaluated network must expose the requested features.
        stored = deserialize_export_weights({"model": record["model"]})
        support = model_supports_embedding(stored)
    bind_eager_state(model, record)
    return model, support


def load_model(
    source: str | torch.nn.Module | dict[str, Any],
    head: CheckpointHead,
    device: str | torch.device | None,
) -> ModelBinding:
    """Load a checkpoint, a caller's model, a portable record or a frozen program."""
    target = None if device is None else resolve_device(device)
    if isinstance(source, str):
        if source.endswith((".pt2", ".pte")):
            resolve_checkpoint_head(None, head)
            return _load_archive(source, target)
        if not source.endswith(".pt"):
            raise ValueError(
                f"Unsupported model file '{source}'. Expected a .pt training "
                "checkpoint or a .pt2 or .pte deployment archive."
            )
    elif head is not None:
        raise ValueError("A head can only be selected on a checkpoint")

    if target is None:
        target = backend_device()
    with kernel_target(target):
        support = None
        if isinstance(source, str):
            from deepmd.model import (
                restore_model_state,
            )

            selected = select_checkpoint_head(load_model_state(source), head)
            # Inspection retains the training script. A snapshot for export
            # includes only the selected head and its canonical task name.
            script, params = selected.script, selected.params
            model = restore_model_state(selected.state)
        elif isinstance(source, dict):
            script = params = deepcopy(source.get("model_def_script") or {})
            model, support = restore_weights(source)
        else:
            raw = source.get_model_def_script()
            script = params = json.loads(raw) if raw else {}
            # The caller can resume training or move the original module
            # independently of the prediction and feature weights.
            model = deepcopy(source)

        model = model.to(target).eval()
        metadata = collect_common_graph_metadata(model, lower_kind="graph")
        if support is not None:
            metadata["supports_embedding"] = support
        return ModelBinding(
            runner=LiveGraph(model, target, infer_compile_enabled()),
            device=target,
            metadata=metadata,
            output_def=model.model_output_def(),
            script=script,
            params=params,
        )


def _load_archive(path: str, device: torch.device | None) -> ModelBinding:
    """Bind a frozen program without materializing its portable feature weights."""
    ensure_exported_kernels()
    fold = None
    if path.endswith(".pte"):
        if device is None:
            device = backend_device()
        program, records = load_pte(path)
        if any(
            t.device != device
            for t in program.state_dict.values()
            if isinstance(t, torch.Tensor)
        ):
            program = place_program(
                program, device, frozenset(records.metadata.get("host_inputs", ()))
            )
        runner = program.module()
    else:
        records = read_archive(path, for_inference=True)
        # A compiled package fixes the device type. Its portable feature
        # weights must follow the package even when the host defaults to CUDA.
        target = records.metadata.get("program_layout", {}).get("device")
        if target not in ("cpu", "cuda"):
            raise ValueError(
                f"Expected a CPU or CUDA deployment target for {path!r}, "
                f"got {target!r}. Re-freeze the model with the current DeePMD-kit."
            )
        if device is None:
            device = torch.device("cpu") if target == "cpu" else backend_device()
        if device.type != target:
            raise ValueError(
                f"'{path}' was compiled for {target} and cannot run on {device}. "
                "Freeze the model on the requested device type."
            )

        package = load_package(path, device)
        if records.charge_state is not None:
            fold = ChargeStateFold(
                records.metadata,
                package,
                load_package(records.charge_state, device),
                device,
            )
        runner = BoxedGraph(
            package,
            device,
            tuple(records.metadata["output_keys"]),
            records.checkpoint,
        )

    script = records.model_def_script or {}
    return ModelBinding(
        runner=runner,
        device=device,
        metadata=records.metadata,
        output_def=records.output_def,
        script=script,
        params=script,
        model_json=records.model_json,
        charge_state_fold=fold,
    )
