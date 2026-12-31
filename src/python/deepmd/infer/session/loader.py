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
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.config.branches import (
    CheckpointHead,
    resolve_checkpoint_head,
)
from deepmd.execution.bindings.records import (
    restore_feature_model,
)
from deepmd.execution.checkpoint import (
    load_model_state,
    select_checkpoint_head,
)
from deepmd.execution.kernels import (
    register_archive_kernels,
)
from deepmd.execution.kernels.dispatch import (
    backend_device,
    kernel_target,
)
from deepmd.execution.programs.aoti import (
    load_package,
)
from deepmd.execution.programs.archive import (
    ArchiveMember,
    load_pte,
    place_program,
    read_archive,
)
from deepmd.execution.programs.contract import (
    CanonicalStatus,
    resolve_canonical_lower,
)
from deepmd.execution.programs.metadata import (
    input_metadata,
    program_metadata,
)
from deepmd.execution.runtime import (
    torch,
)
from deepmd.execution.runtime.device import (
    resolve_device,
)
from deepmd.execution.runtime.policy import (
    infer_activation_checkpointing,
    validation_policy,
)
from deepmd.infer.graph.program import (
    BoxedGraph,
    LiveGraph,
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
    model_json: str | bytes | ArchiveMember = b""
    charge_state_fold: ChargeStateFold | None = None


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
    with kernel_target(target), validation_policy(None):
        support = None
        if isinstance(source, str):
            from deepmd.execution.bindings.factory import (
                restore_model_state,
            )

            selected = select_checkpoint_head(load_model_state(source), head)
            # Inspection retains the training script. A snapshot for export
            # includes only the selected head and its canonical task name.
            script, params = selected.script, selected.params
            model = restore_model_state(selected.state)
        elif isinstance(source, dict):
            script = params = deepcopy(source.get("model_def_script") or {})
            model, support = restore_feature_model(source)
        else:
            raw = source.get_model_def_script()
            script = params = json.loads(raw) if raw else {}
            # The caller can resume training or move the original module
            # independently of the prediction and feature weights.
            model = deepcopy(source)
            # Recompute activations according to this session, independently
            # of the trainer's validation schedule.
            checkpoint = infer_activation_checkpointing()
            for module in model.modules():
                bind = getattr(module, "set_activation_checkpointing", None)
                if bind is not None:
                    bind(checkpoint)

        model = model.to(target).eval()
        candidate = resolve_canonical_lower(model, device=target, live=True)
        if candidate.status is CanonicalStatus.REJECTED:
            raise ValueError(candidate.reason)
        route = (
            candidate
            if candidate.engine is not None and candidate.engine.live_enabled()
            else None
        )
        metadata = (
            input_metadata(model)
            if route is None
            else program_metadata(model, canonical_route=route)
        )
        if support is not None:
            metadata["supports_embedding"] = support
        return ModelBinding(
            runner=LiveGraph(model, route),
            device=target,
            metadata=metadata,
            output_def=model.model_output_def(),
            script=script,
            params=params,
        )


def _package_device(
    path: str, target: str, device: torch.device | None
) -> torch.device:
    """Keep the portable feature weights on the compiled program's device."""
    if device is None:
        device = torch.device("cpu") if target == "cpu" else backend_device()
    if device.type != target:
        raise ValueError(
            f"'{path}' was compiled for {target} and cannot run on {device}. "
            "Freeze the model on the requested device type."
        )
    return device


def _load_archive(path: str, device: torch.device | None) -> ModelBinding:
    """Bind a frozen program without materializing its portable feature weights."""
    fold = None
    if path.endswith(".pte"):
        # Exported graphs need the original operator schemas before placement.
        register_archive_kernels()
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
        assert records.package is not None
        device = _package_device(
            path, records.metadata["program_layout"]["device"], device
        )
        if device.type == "cuda":
            register_archive_kernels()
        keys = tuple(records.metadata["output_keys"])

        package = load_package(
            records.package.path, device, records.metadata["program_layout"], keys
        )
        if records.charge_state is not None:
            rebuild = load_package(
                records.charge_state,
                device,
                records.metadata["charge_state_layout"],
                None,
            )
            fold = ChargeStateFold(records.metadata, package, rebuild, device)
        checkpoint = None
        if records.checkpoint is not None:
            checkpoint = partial(
                load_package,
                records.checkpoint,
                device,
                records.metadata["checkpoint_layout"],
                keys,
            )
        runner = BoxedGraph(package, device, keys, checkpoint)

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
