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

from deepmd.backend.pt_expt import (
    FITTING_PRODUCTS,
)
from deepmd.dpmodel.fitting.general_fitting import (
    GeneralFitting,
)
from deepmd.dpmodel.serialization import (
    bounded_neighbors,
    execution_model,
)
from deepmd.pt_expt.export.aoti import (
    CUDAFreezeProfile,
    prepare_cuda_freeze,
)
from deepmd.pt_expt.export.archive import (
    LOWER_INPUT_KINDS,
    deserialize_export_model,
)
from deepmd.pt_expt.export.charge_state import (
    ChargeStateRebuild,
)
from deepmd.pt_expt.export.serialization import (
    serialize_model,
)
from deepmd.pt_expt.kernels.utils import (
    backend_device,
    kernel_target,
)
from deepmd.pt_expt.model.graph_lower import (
    CanonicalRoute,
    CanonicalStatus,
    model_exports_graph_lower,
    model_uses_bounded_neighbors,
    resolve_canonical_lower,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    CANONICAL_LOWER_KIND,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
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
_DPA4_SERIALIZED_TYPES = frozenset(("dpa4", "SeZM"))
_LEVEL_TWO_GRAPH_TYPES = frozenset(("dpa1", "dpa4c", "se_atten", "se_atten_v2"))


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
    *, dpa4: bool, aoti: bool, graph: bool, device: torch.device
) -> dict[str, str]:
    """Bind only operators supported by the selected backend and target."""
    from deepmd.pt_expt.kernels.utils import (
        cuda_infer_level,
    )

    if dpa4:
        levels = dict.fromkeys(_DPA4_EAGER_ONLY, "0")
        if device.type != "cuda":
            return {**levels, "DP_TRITON_INFER": "0", "DP_CUDA_INFER": "0"}
        if aoti:
            for key in ("DP_TRITON_INFER", "DP_CUDA_INFER"):
                if key not in os.environ:
                    levels[key] = "2"
            return levels
    else:
        levels = {}
    if graph and device.type == "cuda" and cuda_infer_level() < 2:
        levels["DP_CUDA_INFER"] = "2"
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

    from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
        prepare_triton_value_path_weights,
    )

    prepare_triton_value_path_weights(model)


def _reject_unmerged_experts(model: torch.nn.Module) -> None:
    """Refuse a model whose experts are still mixed by a router.

    A deployed model has its experts merged for one scenario by
    ``dp --pt-expt moe-merge``; the weights of elements may remain.
    """
    from deepmd.dpmodel.model.expert_merge import (
        has_expert_router,
    )

    if has_expert_router(model):
        raise ValueError(
            "the model mixes experts by a router; merge them for a scenario "
            "with `dp --pt-expt moe-merge` and export the merged model"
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
    from deepmd.pt_expt.model.vacuum import (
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

    levels = (
        "DP_CUDA_INFER",
        "DP_TRITON_INFER",
        "DP_CUTILE_INFER",
        "DP_CUTE_INFER",
        "DP_CUDA_TRAIN",
        "DP_TRITON_TRAIN",
        "DP_AMP_INFER",
    )
    with _kernel_levels(dict.fromkeys(levels, "0"), torch.device("cpu")):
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

    @property
    def graph(self) -> bool:
        return self.lower_kind != "nlist"


def _export_model(record: dict) -> torch.nn.Module:
    """Fold case columns before checking fitting layouts or packing any weights."""
    model = deserialize_export_model(record)
    _fold_case_embeddings(model)
    return model.eval()


def deployment_lower(
    model: torch.nn.Module, requested: str | None, *, prefer_graph: bool
) -> str:
    """Choose the model's input layout before selecting a graph implementation.

    A full-neighborhood model cannot use a selection-limited neighbor list.
    The live graph call can support models that have no graph export interface.
    """
    atomic = getattr(model, "atomic_model", None)
    if atomic is None:
        raise NotImplementedError(
            f"{type(model).__name__} does not expose an atomic model for export."
        )
    requires_graph = atomic.requires_full_neighbor_list()
    if requested == "nlist":
        if requires_graph:
            raise ValueError(
                f"{type(model).__name__} requires all neighbors within the cutoff "
                "and cannot use lower_kind='nlist'. Use the graph lower."
            )
        return "nlist"
    available = model_exports_graph_lower(model)
    if not available and requires_graph:
        raise ValueError(
            f"{type(model).__name__} requires all neighbors within the cutoff "
            "and has no graph export interface."
        )
    traceable = available and atomic.supports_graph_export()
    if requested in (None, "auto"):
        if not requires_graph and (
            not prefer_graph or not traceable or model_uses_bounded_neighbors(model)
        ):
            return "nlist"
        requested = "graph"
    if not available:
        if model.has_spin():
            raise NotImplementedError(
                "graph-form export supports only the native spin scheme; "
                "virtual-atom spin models export with the dense lower"
            )
        raise ValueError(
            "lower_kind='graph' requires a graph-eligible model with a graph export interface."
        )
    if requested == "graph" and not traceable:
        raise NotImplementedError(
            "graph-form export of a compressed descriptor requires its "
            "float32 fused graph operator on the target device."
        )
    return requested


def _check_required_route(route: CanonicalRoute, lower_kind: str) -> None:
    if lower_kind != CANONICAL_LOWER_KIND and route.required:
        raise ValueError(
            f"This compressed {route.evaluator} model requires the compact canonical "
            "lower. Use automatic selection with .pt2 or freeze without compression."
        )


def resolve_export(
    model_file: str,
    data: dict,
    lower_kind: str | None,
    *,
    device: torch.device | None = None,
    override: dict | None = None,
) -> ExportSnapshot:
    """Resolve a source ABI under the kernel policy used to construct its target."""
    aoti = model_file.endswith(".pt2")
    record = data["model"]
    if lower_kind not in (None, "auto") and lower_kind not in LOWER_INPUT_KINDS:
        raise ValueError(
            f"Unsupported lower_kind {lower_kind!r}; expected one of "
            f"{sorted(LOWER_INPUT_KINDS)}."
        )

    target = backend_device(device)
    bound = bounded_neighbors(data)
    automatic = lower_kind in (None, "auto")
    if automatic and bound is not None:
        lower_kind = "nlist" if bound else "graph"
    elif not automatic and bound is not None and (lower_kind == "nlist") != bound:
        # An explicit change of neighborhood is subject to the weights' own
        # constraints. Binding the source program first can disable a valid
        # graph interface. Descriptor restrictions remain part of the weights.
        data = {"model": execution_model(data)}
    graph = lower_kind not in (None, "nlist")

    descriptors = tuple(
        dict.fromkeys(
            component["type"]
            for component in _serialized_components(record)
            if component.get("@class") == "Descriptor"
        )
    )
    # In mixed families the DPA1/DPA4C graph policy takes precedence.
    dpa4 = not _DPA4_SERIALIZED_TYPES.isdisjoint(
        descriptors
    ) and _LEVEL_TWO_GRAPH_TYPES.isdisjoint(descriptors)

    def build(
        source: dict, levels: dict[str, str]
    ) -> tuple[torch.nn.Module, CanonicalRoute]:
        with _kernel_levels(levels, target):
            model = _export_model(source)
            route = resolve_canonical_lower(model, device=target)
        if route.status is CanonicalStatus.REJECTED:
            raise ValueError(route.reason)
        return model, route

    levels = kernel_levels(dpa4=dpa4, aoti=aoti, graph=graph, device=target)
    model, route = build(data, levels)
    with _kernel_levels(levels, target):
        lower_kind = deployment_lower(
            model, lower_kind, prefer_graph=aoti and lower_kind == "auto"
        )
    if graph != (lower_kind != "nlist"):
        # A descriptor binds its operators at construction. Rebuild only if
        # the resolved layout calls for different kernel levels.
        actual = kernel_levels(
            dpa4=dpa4, aoti=aoti, graph=lower_kind != "nlist", device=target
        )
        if levels != actual:
            levels = actual
            model, route = build(data, levels)
    if (
        lower_kind == "graph"
        and automatic
        and aoti
        and route.status is CanonicalStatus.SELECTED
    ):
        lower_kind = CANONICAL_LOWER_KIND
    _check_required_route(route, lower_kind)
    if lower_kind == CANONICAL_LOWER_KIND:
        if not hasattr(model, "forward_lower_canonical_graph_exportable"):
            raise NotImplementedError(
                f"{type(model).__name__} has no compact canonical export interface"
            )
        if route.status is not CanonicalStatus.SELECTED:
            raise NotImplementedError(
                "compact canonical export requires an eligible CUDA graph model "
                "without frame or atomic parameters"
            )
    # A portable record may store tables absent from the trace. Enforce its
    # neighborhood and evaluator requirements without tracing those tables.
    if override is not None and any(
        component.get("@class") == "Descriptor"
        for component in _serialized_components(override["model"])
    ):
        stored, stored_route = build(override, levels)
        if lower_kind == "nlist":
            deployment_lower(stored, lower_kind, prefer_graph=False)
        _check_required_route(stored_route, lower_kind)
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
        configured backend device.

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
    snapshot: ExportSnapshot,
    *,
    do_atomic_virial: bool,
    with_comm: bool,
    fitting_precision: str = "auto",
) -> PreparedModel:
    """Prepare one host tracing copy, including target-specific launch choices."""
    from deepmd.pt_expt.execution.capabilities import (
        check_graph_trace_torch_version,
    )
    from deepmd.pt_expt.export.metadata import (
        archive_metadata,
    )
    from deepmd.pt_expt.kernels.autotune import (
        run_autotune,
    )
    from deepmd.pt_expt.kernels.utils import (
        set_dpa4_export_device,
    )

    model, route = snapshot.model, snapshot.route
    if fitting_precision not in FITTING_PRODUCTS:
        raise ValueError(f"Unknown fitting_precision {fitting_precision!r}")
    requested = FITTING_PRODUCTS[fitting_precision]
    products = 0
    dpa4c_export = snapshot.aoti and route is not None and route.evaluator == "dpa4c"
    _reject_unmerged_experts(model)
    # The mesh evaluation of a periodic frame follows its cell, independently
    # of the reciprocal summation selected for training.
    for module in model.modules():
        if (use_mesh := getattr(module, "use_mesh_evaluation", None)) is not None:
            use_mesh()

    if snapshot.graph:
        check_graph_trace_torch_version(model)
    # Folding on the host avoids an accelerator copy of the isolated-atom graph.
    model.to("cpu")
    with torch.no_grad(), _cpu_reference_descriptors(model):
        model.fold_vacuum_reference()

    target = snapshot.target_device
    profile = None
    if target.type == "cuda" and (snapshot.aoti or route is not None):
        profile = prepare_cuda_freeze(model, graph=snapshot.graph)
    set_dpa4_export_device(model, target)
    if route is not None:
        if requested and dpa4c_export:
            assert route.engine is not None
            route = route.engine.prepare_split_fitting(route, requested)
            if route.packed_weights is not None:
                products = requested
        route = route.prepare_weights(snapshot=True)
        snapshot = dataclasses.replace(snapshot, route=route)
    if fitting_precision != "auto" and (not dpa4c_export or products != requested):
        raise ValueError(
            f"{fitting_precision} requires a supported compressed CUDA DPA4C .pt2 export"
        )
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
    metadata["do_atomic_virial"] = do_atomic_virial
    if route is not None and route.evaluator == "dpa4c":
        metadata.update(
            fitting_precision=fitting_precision,
            fitting_products=products,
            fitting_readout_folded=bool(
                products and route.packed_weights.readout is not None
            ),
        )
    fold = ChargeStateRebuild.for_model(snapshot, metadata) if snapshot.aoti else None
    return PreparedModel(snapshot, metadata, profile, tuple(units), fold)
