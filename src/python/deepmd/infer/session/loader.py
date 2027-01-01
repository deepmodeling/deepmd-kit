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

from deepmd.device import (
    resolve_device,
)
from deepmd.execution.bindings.records import (
    restore_feature_model,
)
from deepmd.execution.contract import (
    CanonicalStatus,
    resolve_canonical_lower,
)
from deepmd.execution.kernels import (
    register_archive_kernels,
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
from deepmd.execution.programs.metadata import (
    input_metadata,
    program_metadata,
)
from deepmd.execution.runtime import (
    torch,
)
from deepmd.execution.runtime.policy import (
    infer_activation_checkpointing,
    validation_policy,
)
from deepmd.execution.runtime.target import (
    backend_device,
    kernel_target,
)
from deepmd.infer.graph.program import (
    BoxedGraph,
    GraphProgram,
    LiveGraph,
)
from deepmd.infer.session.charge_state import (
    ChargeStateFold,
)
from deepmd.options import (
    CheckpointHead,
    resolve_checkpoint_head,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.output_def import (
        ModelOutputDef,
    )


@dataclass(frozen=True)
class ModelBinding:
    """A selected program and the records needed independently of its execution."""

    runner: GraphProgram
    device: torch.device
    metadata: dict[str, Any]
    output_def: ModelOutputDef
    script: dict[str, Any]
    params: dict[str, Any]
    model_json: str | bytes | ArchiveMember = b""
    charge_state_fold: ChargeStateFold | None = None


@dataclass(frozen=True)
class LiveWeights:
    """A private copy of a selected head, ready to bind or export."""

    model: torch.nn.Module
    device: torch.device
    script: dict[str, Any]
    params: dict[str, Any]
    supports_embedding: bool | None = None


@torch.inference_mode(False)
def restore_live_model(
    source: str | torch.nn.Module | dict[str, Any],
    head: CheckpointHead,
    device: str | torch.device | None,
) -> LiveWeights:
    """Resolve one independent set of weights for the target device."""
    if isinstance(source, str):
        if not source.endswith(".pt"):
            raise ValueError(
                f"Unsupported model file '{source}'. Expected a .pt training "
                "checkpoint or a .pt2 or .pte deployment archive."
            )
        from deepmd.files import (
            check_output_paths,
        )
        from deepmd.loggers import (
            log_destinations,
        )

        if logs := log_destinations():
            check_output_paths(logs, [source])
    elif head is not None:
        raise ValueError("A head can only be selected on a checkpoint")

    target = backend_device() if device is None else resolve_device(device)
    with kernel_target(target), validation_policy(None):
        if isinstance(source, str):
            from deepmd import (
                checkpoint,
            )

            saved = checkpoint.read(source)
            name = saved.tasks.resolve(head)
            return LiveWeights(
                saved.restore(name).eval(),
                target,
                saved.definition,
                saved.tasks.definition(name),
            )
        if isinstance(source, dict):
            script = deepcopy(source.get("model_def_script") or {})
            model, support = restore_feature_model(source)
            return LiveWeights(model.eval(), target, script, deepcopy(script), support)
        if not isinstance(source, torch.nn.Module):
            raise TypeError(
                "Expected a model path, PyTorch module or model record, "
                f"got {type(source).__name__}."
            )
        raw = source.get_model_def_script()
        script = json.loads(raw) if raw else {}
        # A caller can resume training or move its original module
        # independently of this session and its activation policy.
        model = deepcopy(source)
        checkpoint = infer_activation_checkpointing()
        for module in model.modules():
            bind = getattr(module, "set_activation_checkpointing", None)
            if bind is not None:
                bind(checkpoint)
        return LiveWeights(model.to(target).eval(), target, script, deepcopy(script))


@torch.inference_mode(False)
def bind_live_model(weights: LiveWeights) -> ModelBinding:
    """Select a live prediction program for this head and device."""
    device = weights.device
    with kernel_target(device), validation_policy(None):
        model = weights.model.to(device).eval()
        candidate = resolve_canonical_lower(model, device=device, live=True)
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
        if weights.supports_embedding is not None:
            metadata["supports_embedding"] = weights.supports_embedding
        return ModelBinding(
            runner=LiveGraph(model, route),
            device=device,
            metadata=metadata,
            output_def=model.model_output_def(),
            script=weights.script,
            params=weights.params,
        )


def load_model(
    source: str | torch.nn.Module | dict[str, Any],
    head: CheckpointHead,
    device: str | torch.device | None,
) -> ModelBinding:
    """Load a checkpoint, a caller's model, a weight record or a frozen program."""
    if isinstance(source, str) and source.endswith((".pt2", ".pte")):
        resolve_checkpoint_head(None, head)
        return _load_archive(source, None if device is None else resolve_device(device))
    return bind_live_model(restore_live_model(source, head, device))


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
        records = read_archive(path, mode="inference")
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
        load_recompute_program = None
        if records.checkpoint is not None:
            load_recompute_program = partial(
                load_package,
                records.checkpoint,
                device,
                records.metadata["checkpoint_layout"],
                keys,
            )
        runner = BoxedGraph(package, device, keys, load_recompute_program)

    script = records.model_def_script or {}
    return ModelBinding(
        runner=runner,
        device=device,
        metadata=records.metadata,
        output_def=records.output_def,
        script=script,
        params=deepcopy(script),
        model_json=records.model_json,
        charge_state_fold=fold,
    )
