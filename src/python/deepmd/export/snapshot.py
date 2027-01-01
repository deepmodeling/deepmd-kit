# SPDX-License-Identifier: LGPL-3.0-or-later
"""Selection and preparation of one deployment model for all its programs."""

from __future__ import (
    annotations,
)

import contextlib
import dataclasses
import logging
import os
from threading import (
    RLock,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.components import (
    DPA4_TYPES,
)
from deepmd.dpmodel.fitting.general_fitting import (
    GeneralFitting,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
    bounded_neighbors,
)
from deepmd.execution.bindings.records import (
    deserialize_export_model,
    enable_mesh_evaluation,
    serialize_model,
)
from deepmd.execution.contract import (
    CanonicalRoute,
    CanonicalStatus,
    ModelParts,
    can_export_selected_graph,
    resolve_canonical_lower,
)
from deepmd.execution.kernels.dispatch import (
    cuda_infer_level,
    set_dpa4_export_device,
)
from deepmd.execution.programs.archive import (
    LOWER_INPUT_KINDS,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.execution.runtime.target import (
    backend_device,
    kernel_target,
)
from deepmd.export.aoti import (
    prepare_cuda_freeze,
)
from deepmd.export.charge_state import (
    ChargeStateRebuild,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.execution.contract import (
        CUDAFreezeProfile,
    )

log = logging.getLogger(__name__)

# Inductor options and operator registration are process-wide.
_export_lock = RLock()


@contextlib.contextmanager
def _kernel_levels(levels: dict[str, str], device: torch.device) -> Iterator[None]:
    """Bind operator levels and the actual target for a CPU-traced program."""
    with _export_lock, kernel_target(device, trace_levels=levels):
        yield


# DPA4 uses the FP32 Triton mixing stack at level two. Level three uses
# split-compensated FP16 products and can perturb forces on wider models.
# The fused CUDA convolution selects blocks within the device's per-edge
# arithmetic budget. cuTile and CuTe support eager evaluation only.
_DPA4_EAGER_ONLY = ("DP_CUTILE_INFER", "DP_CUTE_INFER")


def _serialized_components(value: Any) -> Iterator[dict]:
    """Visit typed components, including descriptors in nested energy models."""
    if isinstance(value, dict):
        if isinstance(value.get("type"), str):
            yield value
        for item in value.values():
            yield from _serialized_components(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _serialized_components(item)


def kernel_levels(
    *, dpa4: bool, aoti: bool, bounded: bool, device: torch.device
) -> dict[str, str]:
    """Bind operators supported by the export format and target device."""
    if not is_nvidia(device):
        return {}
    levels = dict.fromkeys(_DPA4_EAGER_ONLY, "0") if dpa4 else {}
    if dpa4 and aoti:
        for key in ("DP_TRITON_INFER", "DP_CUDA_INFER"):
            if key not in os.environ:
                levels[key] = "2"
    elif not bounded and cuda_infer_level() < 2:
        levels["DP_CUDA_INFER"] = "2"
    elif aoti and "DP_CUDA_INFER" not in os.environ:
        levels["DP_CUDA_INFER"] = "1"
    return levels


def _reject_unmerged_experts(model: torch.nn.Module) -> None:
    """Refuse a model whose experts are still mixed by a router.

    A deployed model has its experts merged for one scenario by
    ``dp moe-merge``. Element-specific weights may remain.
    """
    from deepmd.dpmodel.model.expert_merge import (
        has_expert_router,
    )

    if has_expert_router(model):
        raise ValueError(
            "the model mixes experts by a router; merge them for a scenario "
            "with `dp moe-merge` and export the merged model"
        )


def _case_fittings(model: torch.nn.Module) -> list[GeneralFitting]:
    """Collect the fittings whose first layer depends on the selected case."""
    return [
        module
        for module in model.modules()
        if isinstance(module, GeneralFitting) and module.dim_case_embd
    ]


def _fold_case_embeddings(model: torch.nn.Module) -> None:
    """Fold each fixed case embedding when the fitting network supports it."""
    for fitting in _case_fittings(model):
        fitting.fold_case_embedding()
        if fitting.dim_case_embd:
            log.warning(
                "Export retains the case embedding and uses unfused operators "
                "for this fitting network."
            )


@contextlib.contextmanager
def _cpu_reference_descriptors(model: torch.nn.Module) -> Iterator[None]:
    """Temporarily use CPU reference descriptors for the eager vacuum fold.

    Deployment descriptors bind accelerator operators at construction, before
    they move to CPU for fake tracing. Changing their device or the kernel
    environment cannot unbind those operators. Static FP64 biases use the
    portable atomic model directly. Other references need an eager CPU
    descriptor while folding. Tracing retains the deployment bindings.
    """
    from deepmd.dpmodel.atomic_model.dp_atomic_model import (
        DPAtomicModel,
    )
    from deepmd.execution.vacuum import (
        uses_fp64_vacuum,
    )

    atomic_models = [
        module
        for module in model.modules()
        if isinstance(module, DPAtomicModel)
        and module.fitting_net.needs_vacuum_descriptor()
        and not uses_fp64_vacuum(module)
    ]
    if not atomic_models:
        yield
        return

    with _kernel_levels({"DP_AMP_INFER": "0"}, torch.device("cpu")):
        originals = []
        try:
            for atomic_model in atomic_models:
                descriptor = atomic_model.descriptor
                reference = type(descriptor).deserialize(descriptor.serialize()).eval()
                originals.append((atomic_model, descriptor))
                atomic_model.descriptor = reference
            yield
        finally:
            for atomic_model, descriptor in originals:
                atomic_model.descriptor = descriptor


@dataclasses.dataclass(frozen=True)
class ExportSnapshot:
    """One case-folded model, the selected evaluator and the target's kernel policy."""

    model: torch.nn.Module
    lower_kind: str
    target_device: torch.device
    route: CanonicalRoute | None
    package: bool
    levels: dict[str, str]
    descriptors: tuple[str, ...]
    dpa4: bool

    @contextlib.contextmanager
    def kernel_policy(self) -> Iterator[None]:
        """Trace and compile with the target's kernels and inference precision."""
        precision = MatmulPrecisionPolicy(enable_tf32=False, device=self.target_device)
        with (
            _kernel_levels(self.levels, self.target_device),
            precision.applied(training=False),
        ):
            yield


def _folded_copy(model: torch.nn.Module, target: torch.device) -> torch.nn.Module:
    if not _case_fittings(model):
        return model
    with _kernel_levels({}, target):
        copy = deserialize_export_model(serialize_model(model, None)).eval()
        _fold_case_embeddings(copy)
    return copy


def resolve_lower_request(lower_kind: str | None) -> tuple[str, bool]:
    """Separate an explicit bounded-neighborhood request from the graph layout."""
    if lower_kind in (None, "auto"):
        return "auto", False
    if lower_kind == "nlist":
        return "graph", True
    if lower_kind in LOWER_INPUT_KINDS:
        return lower_kind, False
    raise ValueError(
        f"Unsupported lower_kind {lower_kind!r}; expected 'auto', 'nlist' "
        f"or one of {sorted(LOWER_INPUT_KINDS)}."
    )


def _auto_compression_route(
    model: torch.nn.Module, target: torch.device
) -> CanonicalRoute | None:
    """Select a stat-free compressed program for an already folded fitting."""
    if model.compression_needs_min_nbor_dist():
        return None
    parts = ModelParts.resolve(model.atomic_model)
    if parts is None:
        return None
    descriptor = parts.learned.descriptor
    check = getattr(descriptor, "auto_compression_ineligibility_reason", None)
    if check is None or getattr(descriptor, "compress", False):
        return None

    reason = model.atomic_model.compression_feature_error() or check()
    if reason is None:
        route = resolve_canonical_lower(model, device=target, as_compressed=True)
        if route.status is not CanonicalStatus.REJECTED:
            return route
        reason = route.reason
    log.warning(
        "Automatic compression is unavailable: %s Freezing without compression.",
        reason,
    )
    return None


def select_auto_export(
    model: torch.nn.Module, *, device: torch.device | None = None, freeze: bool = True
) -> bool | None:
    """Return compression choice for single-domain auto-freeze, or None to stay eager."""
    from deepmd.dpmodel.model.expert_merge import (
        has_expert_router,
    )

    if model_uses_bounded_neighbors(model) or has_expert_router(model):
        return None
    target = backend_device(device)
    with kernel_target(target):
        candidate = _folded_copy(model, target) if freeze else model
        route = _auto_compression_route(candidate, target) if freeze else None
        compress = route is not None
        if route is None:
            route = resolve_canonical_lower(candidate, device=target)
        if route.status is CanonicalStatus.REJECTED:
            return None
        if route.status is CanonicalStatus.SELECTED or can_export_selected_graph(
            candidate
        ):
            return compress
    return None


def resolve_export(
    model_file: str,
    data: dict,
    lower_kind: str | None,
    *,
    device: torch.device | None = None,
) -> ExportSnapshot:
    """Preserve the source neighborhood and select the target graph layout."""
    package = model_file.endswith(".pt2")
    lower_kind, force_bounded = resolve_lower_request(lower_kind)
    if force_bounded:
        data = {**data, "bounded_neighbors": True}

    target = backend_device(device)
    descriptors = tuple(
        dict.fromkeys(
            component["type"]
            for component in _serialized_components(data["model"])
            if component.get("@class") == "Descriptor"
        )
    )
    # A composition containing DPA4C uses its graph kernel policy.
    dpa4 = any(kind in DPA4_TYPES for kind in descriptors) and all(
        kind.lower() != "dpa4c" for kind in descriptors
    )

    bounded = bounded_neighbors(data)
    levels = kernel_levels(
        dpa4=dpa4, aoti=package, bounded=bool(bounded), device=target
    )
    with _kernel_levels(levels, target):
        model = deserialize_export_model(data).eval()
    if bounded is None and model_uses_bounded_neighbors(model):
        # An unmarked portable record resolves its neighborhood at construction.
        # Rebind its operators only if the target policy differs.
        selected = kernel_levels(dpa4=dpa4, aoti=package, bounded=True, device=target)
        if levels != selected:
            levels = selected
            with _kernel_levels(levels, target):
                model = deserialize_export_model(data).eval()

    with _kernel_levels(levels, target):
        # Case columns change the fitting width used to select the evaluator.
        _reject_unmerged_experts(model)
        _fold_case_embeddings(model)
        route = resolve_canonical_lower(model, device=target)
        if route.status is CanonicalStatus.REJECTED:
            raise ValueError(route.reason)
        if lower_kind == "auto":
            lower_kind = (
                CANONICAL_LOWER_KIND
                if package and route.status is CanonicalStatus.SELECTED
                else "graph"
            )
        if lower_kind != CANONICAL_LOWER_KIND and not can_export_selected_graph(model):
            if model.atomic_model.requires_full_neighbors():
                raise ValueError(
                    f"{type(model).__name__} requires all neighbors within the cutoff "
                    "and has no full-neighborhood export interface."
                )
            raise NotImplementedError(
                f"{type(model).__name__} cannot export this graph on {target}."
            )
    if lower_kind != CANONICAL_LOWER_KIND and route.required:
        raise ValueError(
            f"This compressed {route.evaluator} model requires the compact canonical "
            "graph layout. To keep compression, use dp freeze --compress "
            "--lower-kind auto -o MODEL.pt2 with the same checkpoint and task "
            "options. Otherwise, omit --compress."
        )
    if (
        lower_kind == CANONICAL_LOWER_KIND
        and route.status is not CanonicalStatus.SELECTED
    ):
        raise NotImplementedError(
            route.reason
            or "compact canonical export requires an eligible CUDA graph model "
            "without frame or atomic parameters"
        )
    return ExportSnapshot(
        model,
        lower_kind,
        target,
        route if lower_kind == CANONICAL_LOWER_KIND else None,
        package,
        levels,
        descriptors,
        dpa4,
    )


@dataclasses.dataclass(frozen=True)
class PreparedModel:
    """Deployment choices shared by the lower and its optional variants."""

    snapshot: ExportSnapshot
    metadata: dict[str, Any]
    cuda_profile: CUDAFreezeProfile | None
    checkpoint_units: tuple[torch.nn.Module, ...]
    charge_state: ChargeStateRebuild | None


def prepare_model(
    snapshot: ExportSnapshot, *, do_atomic_virial: bool, with_comm: bool
) -> PreparedModel:
    """Prepare one host tracing copy, including target-specific launch choices."""
    from deepmd.execution.kernels.launch.autotune import (
        run_autotune,
    )
    from deepmd.execution.programs.metadata import (
        program_metadata,
    )

    model, route = snapshot.model, snapshot.route
    # The mesh evaluation of a periodic frame follows its cell, independently
    # of the reciprocal summation selected for training.
    enable_mesh_evaluation(model)

    # Folding on the host avoids an accelerator copy of the isolated-atom graph.
    model.to("cpu")
    with torch.no_grad(), _cpu_reference_descriptors(model):
        model.fold_vacuum_reference()

    target = snapshot.target_device
    profile = None
    if is_nvidia(target) and (snapshot.package or route is not None):
        profile = prepare_cuda_freeze(model)
    set_dpa4_export_device(model, target)
    if route is not None:
        if route.fitting_networks:
            from deepmd.execution.kernels.fitting.graph import (
                prepare_fitting_weights,
            )

            prepare_fitting_weights(route.fitting_networks)
        route = route.prepare_weights(snapshot=True)
        if route is not snapshot.route:
            snapshot = dataclasses.replace(snapshot, route=route)
    run_autotune(model, target, route or snapshot.lower_kind)

    # Only the selected graph kernels determine the packed weight layouts
    # and which CSR rows the descriptor can consume directly.
    units = []
    graph_kernels = route is None or route.engine is None
    canonical = graph_kernels and profile is not None and route is not None
    for module in model.modules():
        # Activation retention for a live prediction is independent of the
        # checkpointed program selected by the deployment workspace budget.
        if hasattr(module, "set_activation_checkpointing"):
            if canonical:
                units.append(module)
            else:
                module.set_activation_checkpointing(False)
        if canonical or (graph_kernels and snapshot.dpa4):
            prepare = getattr(module, "prepare_export_weights", None)
            if prepare is not None:
                prepare(target, canonical=canonical)

    metadata = program_metadata(
        model,
        canonical_route=route,
        with_comm=with_comm and snapshot.package,
        device=target,
    )
    metadata["do_atomic_virial"] = do_atomic_virial or not metadata["bounded_neighbors"]
    fold = (
        ChargeStateRebuild.for_model(snapshot, metadata) if snapshot.package else None
    )
    return PreparedModel(snapshot, metadata, profile, tuple(units), fold)
