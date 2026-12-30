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
    serialize_model,
)
from deepmd.execution.kernels.dispatch import (
    backend_device,
    cuda_infer_level,
    kernel_target,
    set_dpa4_export_device,
)
from deepmd.execution.programs.archive import (
    LOWER_INPUT_KINDS,
)
from deepmd.execution.programs.contract import (
    CanonicalRoute,
    CanonicalStatus,
    model_exports_graph_lower,
    resolve_canonical_lower,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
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

    from deepmd.execution.programs.contract import (
        CUDAFreezeProfile,
    )

log = logging.getLogger(__name__)

# Inductor options and operator registration are process-wide.
_export_lock = RLock()


@contextlib.contextmanager
def _kernel_levels(levels: dict[str, str], device: torch.device) -> Iterator[None]:
    """Bind operator levels and the actual target for a CPU-traced program."""
    placement = (
        torch.cuda.device(device)
        if device.type == "cuda" and device.index is not None
        else contextlib.nullcontext()
    )
    with _export_lock, kernel_target(device, trace_levels=levels), placement:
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


def _prepare_dpa4_triton_value_path_weights(
    model: torch.nn.Module,
    *,
    dpa4: bool,
) -> None:
    """Prepare packed weights only for a bound DPA4 Triton value path."""
    if not dpa4:
        return
    if not any(
        getattr(module, "_triton_value_path", None) is not None
        for module in model.modules()
    ):
        return

    from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_value_path import (
        prepare_triton_value_path_weights,
    )

    prepare_triton_value_path_weights(model)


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
    """Fold the fixed case embedding of every fitting into its first layer.

    A deployed model evaluates a single case, so the schema selection, the
    launch tuners and the fused fitting operators see a plain fitting network
    (see :meth:`~deepmd.dpmodel.fitting.general_fitting.GeneralFitting.fold_case_embedding`).
    """
    for fitting in _case_fittings(model):
        fitting.fold_case_embedding()
        if fitting.dim_case_embd:
            log.warning(
                "The case embedding of a fitting network is kept, since the "
                "residual of its first layer adds the input to the output; "
                "the export evaluates that network without the fused fitting "
                "operators."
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
    from deepmd.execution.bindings.vacuum import (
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
    aoti: bool
    levels: dict[str, str]
    descriptors: tuple[str, ...]
    dpa4: bool

    def kernel_policy(self) -> contextlib.AbstractContextManager[None]:
        """Use the kernel levels that bound this model's operators."""
        return _kernel_levels(self.levels, self.target_device)


def _export_model(record: dict) -> torch.nn.Module:
    """Fold case columns before checking fitting layouts or packing any weights."""
    model = deserialize_export_model(record)
    _fold_case_embeddings(model)
    return model.eval()


def resolve_export(
    model_file: str,
    data: dict,
    lower_kind: str | None,
    *,
    device: torch.device | None = None,
) -> ExportSnapshot:
    """Preserve the source neighborhood and select the target graph layout."""
    aoti = model_file.endswith(".pt2")
    automatic = lower_kind in (None, "auto")
    if lower_kind == "nlist":
        # The CLI accepts an explicit request for selection-limited physics.
        # The restored model owns that choice independently of its layout.
        data = {**data, "bounded_neighbors": True}
        lower_kind = "graph"
    elif not automatic and lower_kind not in LOWER_INPUT_KINDS:
        raise ValueError(
            f"Unsupported lower_kind {lower_kind!r}; expected 'auto', 'nlist' "
            f"or one of {sorted(LOWER_INPUT_KINDS)}."
        )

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
    levels = kernel_levels(dpa4=dpa4, aoti=aoti, bounded=bool(bounded), device=target)
    with _kernel_levels(levels, target):
        model = _export_model(data)
    if bounded is None and model_uses_bounded_neighbors(model):
        # An unmarked portable record resolves its neighborhood at construction.
        # Rebind its operators only if the target policy differs.
        selected = kernel_levels(dpa4=dpa4, aoti=aoti, bounded=True, device=target)
        if levels != selected:
            levels = selected
            with _kernel_levels(levels, target):
                model = _export_model(data)

    with _kernel_levels(levels, target):
        route = resolve_canonical_lower(model, device=target)
        if route.status is CanonicalStatus.REJECTED:
            raise ValueError(route.reason)
        if not model_exports_graph_lower(model):
            if model.atomic_model.requires_full_neighbor_list():
                raise ValueError(
                    f"{type(model).__name__} requires all neighbors within the cutoff "
                    "and has no full-neighborhood export interface."
                )
            raise NotImplementedError(
                f"{type(model).__name__} cannot export this graph on {target}."
            )
    if automatic:
        lower_kind = (
            CANONICAL_LOWER_KIND
            if aoti and route.status is CanonicalStatus.SELECTED
            else "graph"
        )
    if lower_kind != CANONICAL_LOWER_KIND and route.required:
        raise ValueError(
            f"This compressed {route.evaluator} model requires the compact canonical "
            "lower. Use automatic selection with .pt2 or freeze without compression."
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
        aoti,
        levels,
        descriptors,
        dpa4,
    )


def compressed_export_unsupported_reason(
    model: torch.nn.Module,
    *,
    device: torch.device | None = None,
) -> str | None:
    """Return why the compressed export of a model would be refused on the target.

    Only case folding changes the fitting layout. That check uses a host
    snapshot so the deployed widths are visible without mutating shared layers.

    Parameters
    ----------
    model
        Uncompressed model to freeze.
    device
        Explicit deployment target device. ``None`` resolves against the
        configured device.

    Returns
    -------
    str or None
        Diagnostic of the refusal, or ``None`` when the compressed archive
        deploys on the target.
    """
    if (reason := model.atomic_model.compression_feature_error()) is not None:
        return reason
    target = backend_device(device)
    if _case_fittings(model):
        with _kernel_levels({}, target):
            model = _export_model(serialize_model(model, None))
    route = resolve_canonical_lower(model, device=target, as_compressed=True)
    return route.reason if route.status is CanonicalStatus.REJECTED else None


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
    from deepmd.execution.programs.capabilities import (
        check_graph_trace_torch_version,
        check_mesh_freeze_torch_version,
    )
    from deepmd.export.metadata import (
        archive_metadata,
    )

    model, route = snapshot.model, snapshot.route
    _reject_unmerged_experts(model)
    # The mesh evaluation of a periodic frame follows its cell, independently
    # of the reciprocal summation selected for training.
    for module in model.modules():
        if (use_mesh := getattr(module, "use_mesh_evaluation", None)) is not None:
            use_mesh()

    check_graph_trace_torch_version(model)
    # Folding on the host avoids an accelerator copy of the isolated-atom graph.
    model.to("cpu")
    with torch.no_grad(), _cpu_reference_descriptors(model):
        model.fold_vacuum_reference()

    target = snapshot.target_device
    profile = None
    if is_nvidia(target) and (snapshot.aoti or route is not None):
        profile = prepare_cuda_freeze(model)
    set_dpa4_export_device(model, target)
    if route is not None:
        route = route.prepare_weights(snapshot=True)
        snapshot = dataclasses.replace(snapshot, route=route)
    run_autotune(model, target, route or snapshot.lower_kind)
    if route is None or route.engine is None:
        _prepare_dpa4_triton_value_path_weights(model, dpa4=snapshot.dpa4)

    units = []
    if profile is not None and route is not None and route.engine is None:
        for module in model.modules():
            if hasattr(module, "set_export_checkpointing"):
                units.append(module)
            if hasattr(module, "_prepare_canonical_csr"):
                module._prepare_canonical_csr(target)

    metadata = archive_metadata(
        model,
        lower_kind=snapshot.lower_kind,
        canonical_route=route,
        with_comm=with_comm and snapshot.aoti,
    )
    if snapshot.aoti:
        check_mesh_freeze_torch_version(metadata)
    metadata["do_atomic_virial"] = do_atomic_virial
    fold = ChargeStateRebuild.for_model(snapshot, metadata) if snapshot.aoti else None
    return PreparedModel(snapshot, metadata, profile, tuple(units), fold)
